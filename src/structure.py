"""Structure and gimbal: printed titanium thrust cone, gimbal joint, vehicle-side frame, two electric gimbal actuators, brackets, shields, small hardware.
Overlap with neighbours is avoided by the numbers in layout.py only."""
import math, random, numpy as np
import mapbox_earcut as _ec
from common import *
import layout as L
G = "Structure and gimbal"; TI, AL, BLK, BOLT = "Titanium 6Al-4V", "Aluminium 7075, clear anodised", "Aluminium 6061, black anodised", "Alloy steel A286, bolts"
NI, SS, PTFE, BRG = "Nickel alloy 718, machined", "Stainless steel 304L", "Glass-filled PTFE", "Bearing steel 440C"
Z3 = np.array([0, 0, 1.0]); Z_SEAT = 424.0; GZ = L.GIMBAL_Z
R1 = 7                      # seed for the random turn of every bolt head
_rnd = random.Random(R1)
PROBES = {}; BOSSES = []

# ================================================================== helpers
def bolt(d, grip, head="twelve", wire=False):
    """Same outline as common.bolt with fewer facets."""
    h = d * (0.9 if head != "socket" else 1.0); s = Manifold.revolve(CrossSection.non_zero([np.array([(0, -grip), (d * .4, -grip), (d / 2, -grip + d * .1), (d / 2, .02), (0, .02)])]), 14)
    if head == "socket":
        b = ccyl(d * .8, 0, h, d * .08) ; a = np.radians(np.arange(6) * 60); return b - prism(np.c_[d * .46 * np.cos(a), d * .46 * np.sin(a)], h - d * .55, h + 1) + s
    a = np.radians(np.arange(24) * 15); R = np.where(np.arange(24) % 2 == 0, .80, .70) * d; b = cham_prism(cs(np.c_[R * np.cos(a), R * np.sin(a)]), d * .1, h, 0, d * .09, .001) - cyl(d * .32, h - d * .25, h + 1, n=10)
    fl = Manifold.revolve(CrossSection.non_zero([np.array([(0, 0), (d * .92, 0), (d * .98, d * .06), (d * .98, d * .16), (d * .92, d * .22), (0, d * .22)])]), 24); m = union([fl, b, s])
    return m - cyl(d * .1, -d, d, n=8).rotate((90, 0, 0)).translate((0, 0, h * .62)) if wire else m
_inst = inst
def inst(key, make, M): return _inst(key, lambda: make().simplify(0.035), M)
# lighter circles than common.py: every mating pair inside this module uses the same ones, joints to neighbours are flat faces or clearance holes
def nseg(r): return 120 if r > 60 else 72 if r > 32 else 48 if r > 14 else 32 if r > 6.5 else 20 if r > 3.2 else 14 if r > 1.2 else 8
def cyl(r, z0, z1, r2=None, n=None): return Manifold.cylinder(z1 - z0, r, r if r2 is None else r2, int(n or nseg(max(r, r2 or 0)))).translate((0, 0, z0))
def ring(ri, ro, z0, z1): return cyl(ro, z0, z1) - cyl(ri, z0 - 1, z1 + 1)
def rev(poly, n=None): return Manifold.revolve(CrossSection.even_odd([np.asarray(poly, float)]), int(n or nseg(max(p[0] for p in poly))))
def ccyl(r, z0, z1, c=0.4): return rev([(0, z0), (r - c, z0), (r, z0 + c), (r, z1 - c), (r - c, z1), (0, z1)], nseg(r))
def cham_prism(cs, z0, z1, c0=0.6, c1=0.6, tol=0.05):
    """Straight extrusion of any 2D outline (holes allowed) with a true 45 degree chamfer on every edge, top and bottom."""
    polys = [np.asarray(p, float) for p in cs.simplify(tol).to_polygons()]; inn = []
    for p in polys:
        e = np.roll(p, -1, 0) - p; e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9); n = np.c_[-e[:, 1], e[:, 0]]; m = n + np.roll(n, 1, 0); d = np.maximum((m * n).sum(1), 0.35); inn.append(m / d[:, None])
    # triangulate each outer loop with its holes
    ar = lambda p: 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)); outs = [i for i, p in enumerate(polys) if ar(p) > 0]; hol = [i for i, p in enumerate(polys) if ar(p) <= 0]
    def inside(q, p):
        x, y = q; a, b = p, np.roll(p, -1, 0); c = (a[:, 1] > y) != (b[:, 1] > y); t = np.zeros(len(p), bool); t[c] = x < (b[c, 0] - a[c, 0]) * (y - a[c, 1]) / (b[c, 1] - a[c, 1]) + a[c, 0]; return t.sum() % 2 == 1
    off = np.cumsum([0] + [len(p) for p in polys]); N = off[-1]; A = np.vstack(polys); D = np.vstack(inn); F = []
    V = np.vstack([np.c_[A + D * c0, np.full(N, z0)], np.c_[A, np.full(N, z0 + c0)], np.c_[A, np.full(N, z1 - c1)], np.c_[A + D * c1, np.full(N, z1)]])
    lay = [0, 1, 2, 3]
    if c0 <= 0: V[:N, 2] = z0; lay = [1, 2, 3]
    if c1 <= 0: lay = lay[:-1]
    for i, p in enumerate(polys):
        k = off[i] + np.arange(len(p)); k1 = off[i] + (np.arange(len(p)) + 1) % len(p)
        for a, b in zip(lay[:-1], lay[1:]): F += [np.stack([a * N + k, a * N + k1, b * N + k1], 1), np.stack([a * N + k, b * N + k1, b * N + k], 1)]
    for o in outs:
        hs = [h for h in hol if inside(polys[h][0], polys[o])]; idx = np.concatenate([off[i] + np.arange(len(polys[i])) for i in [o] + hs]); t = _ec.triangulate_float64(A[idx], np.cumsum([len(polys[i]) for i in [o] + hs]).astype(np.uint32)).reshape(-1, 3).astype(int); q = A[idx][t]
        s = (q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1]); t = np.where((s < 0)[:, None], t[:, ::-1], t); t = idx[t]; F += [lay[-1] * N + t, lay[0] * N + t[:, ::-1]]
    M = Manifold(Mesh(V.astype(np.float32), np.concatenate(F).astype(np.uint32)))
    if str(M.status()) != "No error": raise ValueError(f"cham_prism: {M.status()}")
    return M
def cs(p): return CrossSection.non_zero([np.asarray(p, float)])
def circ(x, y, r, n=None): return CrossSection.circle(r, int(n or nseg(r))).translate((x, y))
def rect(w, h, r=0.0, x=0, y=0):
    c = CrossSection.square((w, h), True)
    if r > 0: c = c.offset(-r, JoinType.Miter).offset(r, JoinType.Round, 2.0, 24)
    return c.translate((x, y))
def bar(p, q, wp, wq=None): return CrossSection.batch_hull([circ(*p, wp / 2, 32), circ(*q, (wq or wp) / 2, 32)])
def cadd(l): return CrossSection.batch_boolean(l, OpType.Add)
def csub(a, l): return CrossSection.batch_boolean([a] + l, OpType.Subtract)
def soften(c, r_in, r_out=0.0):
    """Round the inside corners by r_in and the outside corners by r_out."""
    c = c.offset(r_in, JoinType.Round, 2.0, 24).offset(-r_in, JoinType.Round, 2.0, 24)
    return c.offset(-r_out, JoinType.Round, 2.0, 24).offset(r_out, JoinType.Round, 2.0, 24) if r_out > 0 else c
def along_y(m): return m.rotate((-90, 0, 0))          # local z axis -> y axis
def ycyl(r, y0, y1, x=0, z=0, n=None): return cyl(r, y0, y1, n=n).rotate((-90, 0, 0)).translate((x, 0, z))
def cham(r, a, b, c=0.5, n=None): return ccyl(r, a, b, c)
def T(M, m): return m.transform(np.asarray(M)[:3])
def at(M, p): return (np.asarray(M) @ np.r_[np.asarray(p, float), 1.0])[:3]
def dirn(M, d): return np.asarray(M)[:3, :3] @ np.asarray(d, float)
def P_(id, name, fn, mat, solid, explode=(0, 0, 0), touches=(), notes="", heat=None):
    if not isinstance(solid, Inst): solid = solid.simplify(0.035)
    return Part("st_" + id, name, G, fn, mat, solid, tuple(float(x) for x in explode), ["st_" + t if not t.startswith("=") else t[1:] for t in touches], heat, notes)
def washer(d): return ring(d / 2 + 0.15, d * 1.12, 0, max(0.8, d * 0.16))
def tw(d): return max(0.8, d * 0.16)
def bolts(id, plain, fn, pts, dir, d, grip, base=(0, 0, 0), touches=(), head="twelve", pull=30, wash=True, wire=False):
    """Bolt + washer at each point. pts = points on the clamped surface, dir = the way the heads point, grip = length below that surface."""
    out = []; u = unit(dir); t = tw(d) if wash else 0.0
    for i, p in enumerate(pts):
        tag = f"{id}{i+1:02d}"; nm = f"{plain} {i+1}" if len(pts) > 1 else plain; s = _rnd.uniform(0, 360); b = np.asarray(base, float)
        if wash: out.append(P_(tag + "w", nm.replace("bolt", "bolt washer") if "bolt" in nm else nm + " washer", "Spreads the pressure of the bolt head so it does not dig in.", SS, inst(f"washer{d}", lambda: washer(d), place_matrix(p, u, s)), b + u * pull * 0.6, touches))
        out.append(P_(tag, nm, fn, BOLT, inst(f"bolt{d}_{grip}_{head}_{wire}", lambda: bolt(d, grip + t, head, wire), place_matrix(np.asarray(p, float) + u * t, u, s)), b + u * pull, [tag + "w"] if wash else touches))
    return out
def lock_wire(id, plain, a, b, n, d, base, own):
    """Twisted pair of wire from the head of one bolt to the next. a, b: centres of the clamped faces under the washers, n: the way the heads point."""
    n = unit(n); h = tw(d) + d * .9 * .55; u = unit(np.asarray(b) - np.asarray(a)); v = np.cross(n, u); ln = float(np.linalg.norm(np.asarray(b) - np.asarray(a))); ro = d * .83; M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = u, v, n, a
    def mk():
        k = [(ro * math.cos(t), ro * math.sin(t), h) for t in np.radians(np.linspace(150, 60, 6))]; k2 = [(ln + ro * math.cos(t), ro * math.sin(t), h) for t in np.radians(np.linspace(240, 330, 6))]; C = spline(np.array(k + [(ln / 2, 0, h + .3)] + k2), 46); q = np.arange(8) * np.pi / 4; T_, U, V = frames(C); S = []
        for i in range(len(C)): w = i * .62; x, y = .78 * np.cos(q), .44 * np.sin(q); S.append(C[i] + np.outer(x * math.cos(w) - y * math.sin(w), U[i]) + np.outer(x * math.sin(w) + y * math.cos(w), V[i]))
        return loft_pts(S)
    return P_(id, plain, "Twisted wire that stops the two bolts from turning loose.", "Stainless steel 321, tube", inst(f"wire{d}_{ln:.1f}", mk, M), np.asarray(base, float) + n * 40, own)
def cotter(rp):
    """Bent wire lock pin through a hole along local X at the origin, for a pin of radius rp."""
    r = 0.8; c = path([(-rp - 3.2, 0, 0), (rp + 1.8, 0, 0), (rp + 1.8 + 0.01, rp * 1.0, -0.2), (rp - 1.0, rp + 1.9, -0.2)], [1.2, 1.6], 20); return sweep(c, r, 10) + Manifold.sphere(1.5, 16).translate((-rp - 3.2, 0, 0))
def clevis_pin(id, plain, c, axis, r, half, base, touches, pull=24, spin=0.0):
    """Headed pin through a fork: centre c, along axis, fork outer faces at +-half. Washer and bent lock pin on the far side."""
    u = unit(axis); M = place_matrix(c, u, spin); e = np.asarray(base, float); hh = r * 0.55; zc = -half - 1.0 - 1.4
    mk = lambda: union([rev([(0, -half - 5.2), (r - 0.8, -half - 5.2), (r, -half - 4.4), (r, half), (r * 1.55, half), (r * 1.55, half + hh - 0.4), (r * 1.55 - 0.4, half + hh), (r * 0.6, half + hh), (r * 0.6, half + hh * 0.5), (0, half + hh * 0.5)], nseg(r))]) - ycyl(0.8, -r - 2, r + 2, 0, zc, 10).rotate((0, 0, 90))
    return [P_(id, plain, "Hinge pin that carries the load through the fork and the rod end.", NI, inst(f"cpin{r}_{half}", mk, M), e + u * pull * 1.6, touches),
            P_(id + "_w", plain + " washer", "Keeps the lock pin from rubbing on the fork.", SS, inst(f"cpinw{r}", lambda: ring(r, r * 1.6, 0, 1.0), M @ place_matrix((0, 0, -half - 1.0))), e - u * pull * 0.6, [id]),
            P_(id + "_l", plain + " lock pin", "Bent wire pin that stops the hinge pin from working out.", SS, inst(f"cotter{r}", lambda: cotter(r), M @ place_matrix((0, 0, zc))), e - u * pull, [id])]

# ================================================================== smooth blended bodies from a distance function
def lev(F, b, h):
    """Manifold.level_set with a vectorised function: the first pass only records the grid points, the second replays the values."""
    pts = []; ap = pts.append
    def rec(x, y, z): ap((x, y, z)); return -1.0
    Manifold.level_set(rec, b, h); P = np.array(pts); V = np.concatenate([F(q) for q in np.array_split(P, max(1, len(P) // 200000))]); it = iter(V.tolist())
    return Manifold.level_set(lambda x, y, z: next(it), b, h)
def smax(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.maximum(a, b) + h * h * k * 0.25
def smin(a, b, k): return -smax(-a, -b, k)
def chain(P, C, R):
    """Distance (positive inside) to a chain of tapered round members through points C with radii R."""
    C = np.asarray(C, float); R = np.broadcast_to(np.asarray(R, float), (len(C),)); d = np.full(len(P), -1e9)
    for a, b, ra, rb in zip(C[:-1], C[1:], R[:-1], R[1:]):
        ab = b - a; t = np.clip((P - a) @ ab / (ab @ ab), 0, 1); d = np.maximum(d, ra + (rb - ra) * t - np.linalg.norm(P - a - t[:, None] * ab, axis=1))
    return d
def slab(P, M, hx, hy, hz, r):
    """Rounded box, centred at M, positive inside."""
    q = np.abs((P - np.asarray(M)[:3, 3]) @ np.asarray(M)[:3, :3]) - (np.array([hx, hy, hz]) - r); return r - np.linalg.norm(np.maximum(q, 0), axis=1) - np.minimum(q.max(1), 0)
def thin(m, target):
    """Fewer triangles where the surface is calm, many where it bends (quadric error). Falls back to the kernel's own method if the result is not a clean solid."""
    import fast_simplification as fs
    q = m.to_mesh(); v, f = np.asarray(q.vert_properties)[:, :3].astype(np.float32), np.asarray(q.tri_verts).astype(np.int32)
    for t in (target, target * 1.3, target * 1.7):
        if t >= len(f): break
        a, b = fs.simplify(v, f, target_count=int(t), agg=5.0); k = Manifold(Mesh(np.asarray(a, np.float32), np.asarray(b, np.uint32)))
        if str(k.status()) == "No error" and len(k.decompose()) == len(m.decompose()) and abs(k.volume() / m.volume() - 1) < 0.01: return k
    return m.simplify(0.2)
def relax(m, F, steps=2):
    """Pull the mesh points onto the true surface."""
    def f(p):
        p = np.asarray(p, float).copy(); e = 0.05
        for _ in range(steps):
            v = F(p); g = np.stack([(F(p + d) - F(p - d)) / (2 * e) for d in np.eye(3) * e], 1); s = np.clip(-v / np.maximum((g * g).sum(1), 0.2), -0.6, 0.6); p += g * s[:, None]
        return p
    return m.warp_batch(f)

# ================================================================== thrust cone
from scipy.interpolate import PchipInterpolator as _pch
_RZ = _pch([150, 165, 200, 235, 268, 300, 338, 384, 410, 426], [84, 84.3, 84.5, 81.5, 75.5, 68.5, 59, 47.5, 41, 38.5])
def cq(az, z, dr=0.0): return polar(float(_RZ(z)) + dr, az, z)
def member(pts, n=5):
    """Smooth centre line on the cone surface through (azimuth, z, radius) knots -> 3D points and radii."""
    K = np.asarray(pts, float); t = np.r_[0, np.cumsum(np.hypot(np.diff(K[:, 0]) * 1.2, np.diff(K[:, 1])))]; u = np.linspace(0, t[-1], (len(K) - 1) * n + 1); a, z, r = (_pch(t, K[:, i])(u) for i in range(3))
    return np.stack([_RZ(z) * np.cos(np.radians(a)), _RZ(z) * np.sin(np.radians(a)), z], 1), r
LEG = [(15, 154, 6.8), (15, 174, 6.3), (14.4, 192, 7.3), (13, 218, 7.8), (9.5, 255, 8.2), (4, 292, 8.0), (0, 322, 8.0)]
UPR = [(0, 330, 8.6), (6, 345, 7.4), (18, 366, 6.6), (26, 388, 6.4), (27, 418, 7.6)]
DIAG = [(45, 250, 6.0), (39, 268, 5.0), (24, 296, 4.8), (4, 326, 6.0)]
_leg, _upr, _dia = member(LEG), member(UPR), member(DIAG)
_trk = (np.array([cq(0, z) for z in (312, 324, 336)]), np.array([8.5, 9.6, 9.0]))
def _ringA(a): return 249 + 4.5 * (1 - np.cos(np.radians(a * 4))) / 2          # lower ring frame rises over the windows
_rA = (np.array([cq(a, _ringA(a)) for a in np.arange(-10, 56, 5.0)]), 5.2); _rB = (np.array([cq(a, 338 + 5 * math.sin(math.radians(a * 2)) ** 2) for a in np.arange(-10, 56, 5.0)]), 4.2)
_rS = (np.array([cq(a, 224) for a in (-13, -6, 0, 6, 13)]), np.array([5.0, 4.0, 3.6, 4.0, 5.0]))
_rC = (np.array([cq(a, 393) for a in np.arange(20, 71, 5.0)]), 3.6)
_mir = lambda C: C * [1, -1, 1]
def _mir45(C): return C[:, [1, 0, 2]]
_legth = _pch([k[1] for k in LEG], [k[0] for k in LEG]); _upth = _pch([k[1] for k in UPR], [k[0] for k in UPR])
def _lattice(P):
    r = np.hypot(P[:, 0], P[:, 1]); a = np.degrees(np.arctan2(P[:, 1], P[:, 0])); a = np.abs((a + 45) % 90 - 45); t = np.radians(a); z = P[:, 2]; Q = np.stack([r * np.cos(t), r * np.sin(t), z], 1)
    d = smax(chain(Q, *_leg), chain(Q, _mir(_leg[0]), _leg[1]), 7)
    for C, R in (_trk, _upr, (_mir(_upr[0]), _upr[1]), _dia, (_mir45(_dia[0]), _dia[1]), (_mir(_dia[0]), _dia[1]), _rA, _rB, _rC, _rS): d = smax(d, chain(Q, C, R), 7)
    zz = np.clip(z, 151, 425); rm = _RZ(zz); sh = np.abs(r - rm) * 0.97
    # thin webs with windows between the legs of a pair, and in the crotch of the upper branches
    hole = lambda a0, z0, ha, hz: 1 - np.sqrt(((a - a0) * np.pi / 180 * rm / ha) ** 2 + ((z - z0) / hz) ** 2)            # >0 inside an oval window
    w1 = np.minimum.reduce([(_legth(zz) + 2 - a) * np.pi / 180 * rm, z - 206, 318 - z, -hole(0, 203, 17, 17) * 14, -hole(0, 241, 8.5, 11) * 8, -hole(0, 293, 4.0, 9) * 4])
    w2 = np.minimum.reduce([(_upth(np.clip(z, 331, 417)) + 2 - a) * np.pi / 180 * rm, z - 335, 366 - z, -hole(0, 371, 17, 20) * 14])
    d = smax(d, smin(1.6 - sh, w1, 2), 7); d = smax(d, smin(1.6 - sh, w2, 2), 6)
    foot = np.minimum(7.0 - np.abs(r - 84), 160.2 - z); d = smax(d, smin(foot, z - 150, 1), 7)
    col = 6.0 - np.hypot(np.maximum(np.abs(r - 36) - 3.0, 0), np.maximum(np.abs(z - 417) - 3.5, 0)); return smax(d, col, 9)
# --- pads on the cone: name -> (azimuth, radius of the machined face, z, half height, half width, depth)
CPAD = {"act1": (45, 88, 258, 19, 25, 9), "act2": (135, 88, 258, 19, 25, 9), "mfv1": (207, 89, 262, 10, 18, 11), "mfv2": (241, 89, 262, 10, 18, 11),
        "mov1": (333, 89, 258, 10, 18, 11), "mov2": (299, 89, 266, 10, 18, 11), "tbv": (77, 90, 258, 21, 14, 12), "box": (90, 68, 336, 15, 21, 9), "gnd": (250, 51, 414, 6.5, 6.5, 9), "gnd2": (70, 51, 414, 6.5, 6.5, 9), "lift1": (270, 54, 402, 9, 9, 12), "lift2": (90, 54, 402, 9, 9, 12)}
def pad_M(k): a, r, z = CPAD[k][:3]; return place_matrix(polar(r, a, z), radial(a), up=Z3)
STUDS = [(105, 206), (255, 206), (285, 206), (75, 206), (62, 398), (154, 372), (206, 350), (334, 370), (258, 272), (282, 264), (26, 350)]      # azimuth, z of small stud bosses
def stud_M(i):
    a, z = STUDS[i]; k = round(a / 90) * 90; s = 1 if ((a - k + 180) % 360 - 180) > 0 else -1; b = float(_legth(z)) if z < 322 else float(_upth(z)); az = k + s * b; return place_matrix(cq(az, z, 11.5), radial(az), up=Z3)
TIES = [(195, 222), (345, 232), (15, 226), (165, 236), (255, 238), (285, 226)]                 # cable tie loops on the legs
UPL = {"FTP": [(122, 391), (238, 377)], "OTP": [(58, 377), (302, 391)]}                    # tie rod forks: azimuth, z; pivot radius 62
STAY = {"MFV": (222, 336), "MOV": (313, 330)}; R_UPL, R_STAY = 62.0, 80.0
def _pumppin(k, z): p = L.PADS[k + "_UP"]; return np.array([p["pos"][0] + p["dir"][0] * 20.0, 0, z])
RODS = {}                                                                                 # name -> (cone end, other end, pin axis)
for _k, _l in UPL.items():
    for _i, (_a, _z) in enumerate(_l): RODS[f"{_k}{_i+1}"] = (polar(R_UPL, _a, _z), _pumppin(_k, _z), Z3)
for _k, (_a, _z) in STAY.items():
    _p = L.PADS[_k]; _A = polar(R_STAY, _a, _z); _B = _p["pos"] + _p["dir"] * 12 + Z3 * 27; _h = unit((_B - _A) * [1, 1, 0]); RODS[_k] = (_A, _B, np.cross(Z3, _h))
FK = dict(gap=5.0, wall=4.2, r=9.5, hole=4.0)
def fork(A, axis, toward, back=15.0):
    """Machined fork for an 8 mm pin: (solid to add, slot and hole to subtract)."""
    M = place_matrix(A, axis, up=toward); w = FK["gap"] + FK["wall"]; r = FK["r"]
    s = cham_prism(CrossSection.batch_hull([circ(0, 0, r), rect(8, 2 * r, 0, -back + 4, 0)]), -w, w, 0.8, 0.8); g = FK["gap"]
    k = union([cyl(12.5, -g, g), box(60, 40, 2 * g, 0, (30, 0, 0)), cyl(FK["hole"], -30, 30)]); return T(M, s), T(M, k)
def _pads_f(P):
    d = np.full(len(P), -1e3)
    def add(m, f, k=7.0):
        i = np.where(m)[0]
        if len(i): d[i] = smax(d[i], f(P[i]), k)
    for a, r, z, hh, hw, dp in CPAD.values():
        M = place_matrix(polar(r - dp / 2 + 0.6, a, z), radial(a), up=Z3); c = M[:3, 3]; R = np.linalg.norm([hh, hw, dp]) + 12; add(np.linalg.norm(P - c, axis=1) < R, lambda q: slab(q, M, hh + 0.6, hw + 0.6, dp / 2 + 0.6, 3.0))
        s = np.array([c, polar(float(_RZ(z)) - 1, a, z)]); add(np.linalg.norm(P - c, axis=1) < R + 20, lambda q: chain(q, s, min(hh, hw, 9)))
    for i in range(len(STUDS)): M = stud_M(i); s = np.array([at(M, (0, 0, -14)), at(M, (0, 0, -3))]); add(np.linalg.norm(P - s[1], axis=1) < 30, lambda q: chain(q, s, [6.5, 5.6]), 5)
    for k, (A, B, ax) in RODS.items():
        u = unit(B - A); a = math.degrees(math.atan2(A[1], A[0])); kk = round(a / 90) * 90; a = kk + math.copysign(float(_upth(A[2] - 5)), a - kk) if A[2] > 350 else a; s = np.array([cq(a, A[2] - 5, -1), A - u * 11.5]); add(np.linalg.norm(P - s.mean(0), axis=1) < 45, lambda q: chain(q, s, [5.8, 6.6]), 8)
    for x in (-1, 1):                     # root of the lower pump fork
        s = np.array([[x * 78.0, -10, 267], [x * 78.0, 10, 267]]); add(np.linalg.norm(P - s.mean(0), axis=1) < 45, lambda q: chain(q, s, 9), 9); s2 = np.array([[x * 80.0, 0, 254], [x * 78.0, 0, 282]]); add(np.linalg.norm(P - s2.mean(0), axis=1) < 45, lambda q: chain(q, s2, 9), 9)
    return d
def cone_f(P):
    r = np.hypot(P[:, 0], P[:, 1]); near = np.abs(r - _RZ(np.clip(P[:, 2], 151, 426))) < 34; d = np.full(len(P), -20.0); q = P[near]; d[near] = smax(_lattice(q), _pads_f(q), 8); return d
VIB = [dict(az=270, z=318, r=74.5, what="front of the thrust cone"), dict(az=200, z=414, r=46.0, what="top collar of the thrust cone")]
for _v in VIB: BOSSES.append(dict(pos=polar(_v["r"], _v["az"], _v["z"]), dir=radial(_v["az"]), what="vibration", of=_v["what"], owner="st_cone"))
def lo_M(k): p = L.PADS[k]; return place_matrix(p["pos"], p["dir"], up=Z3)
def cached(name, make):
    """The smooth bodies take a minute: keep them on disk under a hash of the code that makes them."""
    import hashlib, os
    src = open(__file__).read(); a = src.index("\n# ================================================================== smooth blended"); b = src.index("\n# ================================================================== gimbal joint"); h = hashlib.sha1((name + (src[a:b] if name == "cone" else src[a:src.index("\n# ================================================================== thrust cone")] + src[src.index("\ndef arm("):src.index("\ndef act_brackets(")] + repr((CPAD, STAY, PADH, FK)))).encode() + open(L.__file__, "rb").read()).hexdigest()[:12]
    d = f"{ROOT}/run/wip/structure"; os.makedirs(d, exist_ok=True); f = f"{d}/{name}_{h}.npz"
    if not os.path.exists(f): m = make().to_mesh64(); np.savez(f, v=np.asarray(m.vert_properties)[:, :3].astype(np.float32), f=np.asarray(m.tri_verts).astype(np.uint32))
    q = np.load(f); return Manifold(Mesh(q["v"], q["f"]))
def cone(h=3.4, n=36000):
    b = (-94, -94, 150.5, 94, 94, 427); m = lev(cone_f, b, h)
    m = relax(m, cone_f).simplify(0.03); add, sub, void = [], [], []
    # hollow legs: smooth voids that join in the nodes, with powder escape holes
    for q in range(4):
        for s in (1, -1):
            f = lambda C: np.stack([C[:, 0], s * C[:, 1], C[:, 2]], 1); C, R = _leg; C = f(C[2:-1]); v = sweep(C, np.maximum(R[2:-1] - 2.7, 1.5), 14); void.append(rotz(v, 90 * q)); e = C[0]; o = unit(e * [1, 1, 0]); void.append(rotz(put(cyl(1.8, -12, 0, n=16), e, o), 90 * q))
            C, R = _upr; C = f(C[2:-2]); void.append(rotz(sweep(C, np.maximum(R[2:-2] - 2.7, 1.5), 14), 90 * q)); e = C[-1]; void.append(rotz(put(cyl(1.5, -12, 0, n=16), e, unit(e * [1, 1, 0])), 90 * q))
        void.append(rotz(sweep(np.array([cq(0, z) for z in np.linspace(306, 348, 9)]), 5.2, 14), 90 * q))
    m = thin(cut(m, void), n)
    foot = rev([(77, 152), (77.6, 152), (90.4, 152), (91, 152.6), (91, 159.4), (90.4, 160), (77.6, 160), (77, 159.4)])
    m = m - (cyl(200, 100, 160)) + foot; m = m - (cyl(200, 140, 200) - cyl(91.6, 130, 201)) - cyl(77, 100, 166)
    m = m - cyl(100, Z_SEAT, 440)
    for k, (a, r, z, hh, hw, dp) in CPAD.items(): sub.append(T(pad_M(k), box(2 * hh + 8, 2 * hw + 8, 16, 0, (0, 0, 8))))          # machined faces
    for i in range(len(STUDS)): sub += [T(stud_M(i), cyl(9, 0, 8)), T(stud_M(i), cyl(2, -11, 0))]
    for A, B, ax in RODS.values(): s, k = fork(A, ax, B - A); add.append(s); sub.append(k)
    for k in ("FTP_LO", "OTP_LO"):         # fork for the lower pump bracket: slot |y|<7, bolts across
        M = lo_M(k); add.append(T(M, box(32, 28, 24, 1.2, (0, 0, 28)))); sub += [T(M, box(60, 14, 60, 0, (0, 0, 8)))] + [T(M, ycyl(3.15, -40, 40, s * 8, 24)) for s in (-1, 1)] + [T(M, ycyl(7.2, 14, 40, s * 8, 24)) for s in (-1, 1)] + [T(M, ycyl(7.2, -40, -14, s * 8, 24)) for s in (-1, 1)] + [T(M, box(60, 60, 14, 0, (0, 0, 7)))] + [T(M, box(16, 26, 14.4, 0, (0, s * 27, 24))) for s in (-1, 1)]
    for v in BOSSES: add.append(boss_add(v["pos"], v["dir"], root=9)); sub.append(boss_cut(v["pos"], v["dir"]))
    for k in range(24): p = polar(86, 7.5 + 15 * k); sub += [cyl(2.65, 140, 165, n=16).translate(tuple(p)), cyl(6.3, 160, 178, n=24).translate(tuple(p))]
    for k in ("act1", "act2", "mfv1", "mfv2", "mov1", "mov2", "tbv", "box"): sub += [put(cyl(q[2] / 2, -13, 1), at(pad_M(k), (q[0], q[1], 0)), dirn(pad_M(k), (0, 0, 1))) for q in PADH[k]]
    for k in ("gnd", "gnd2"): sub.append(T(pad_M(k), cyl(2.5, -10, 1)))
    for k in ("lift1", "lift2"): sub.append(T(pad_M(k), cyl(4, -14, 1)))
    for k in range(8): sub.append(cyl(3, Z_SEAT - 13, Z_SEAT + 1).translate(tuple(polar(35, 45 * k))))
    BM = pad_M("box"); sub += [T(BM, box(66, 48, 30, 0, (0, 0, 15)))] + [T(BM, cyl(6.2, -9, 1).translate((x, y, 0))) for x in (-23, 23) for y in (-14, 14)]
    sub.append(cyl(27, 400, 430)); m = union([m] + add); m = cut(m, sub)
    for a, z in TIES:                     # small loops for cable ties: a bridge standing on the leg
        k = round(a / 90) * 90; s = 1 if a > k else -1; az = k + s * float(_legth(z)); M = place_matrix(cq(az, z, float(_pch(*np.array([(q[1], q[2]) for q in LEG]).T)(z)) - 1.0), radial(az), up=Z3)
        m = m + (T(M, box(8, 14, 8, 1.8, (0, 0, 1.4))) - T(M, box(5, 24, 2.4, 0.3, (0, 0, 2.5))))
    return one(m).simplify(0.05)
PADH = {"act1": [(x, y, 6) for x in (-13, 13) for y in (-19, 19)], "mfv1": [(0, y, 6) for y in (-12, 12)], "tbv": [(x, y, 6) for x in (-15, 15) for y in (-8, 8)], "box": [(x, y, 5) for x in (-9, 9) for y in (-15, 15)]}
PADH["act2"] = PADH["act1"]; PADH["mfv2"] = PADH["mov1"] = PADH["mov2"] = PADH["mfv1"]

# ================================================================== gimbal joint, centre at (0,0,GZ)
def sphere_solid(R, n=None):
    a = np.radians(np.linspace(-90, 90, 31 if R > 15 else 19 if R > 5 else 15)); return rev([(max(R * math.cos(t), 0), R * math.sin(t)) for t in a], n or nseg(R))
def ball_race(R, half, bore, c=0.4):
    """Spherical inner race: ball of radius R cut flat at +-half with a bore."""
    m = sphere_solid(R) ^ cyl(R + 1, -half, half); return m - cyl(bore, -half - 1, half + 1) - cyl(bore + c, half - c, half + 1, r2=bore + c + c + 1) - cyl(bore + c + c + 1, -half - 1, -half + c, r2=bore + c)
def gimbal():
    P = []; up = lambda z: (0, 0, z); c = (0, 0, GZ); RB, RL, RH = 21.0, 22.6, 34.0
    pf = [polar(35, 45 * k, Z_SEAT) for k in range(8)]; rb = [polar(28, 22.5 + 45 * k) for k in range(8)]; tb = [polar(38.5, 45 * k) for k in range(8)]
    # post: flange with spigot, hollow neck, journal, thread
    post = rev([(0, 440), (5, 440), (5, 417), (27, 417), (27, Z_SEAT), (42, Z_SEAT), (42, Z_SEAT + 8.4), (41.4, Z_SEAT + 9), (22, Z_SEAT + 9), (17.5, 434.2), (14.8, 436), (14.2, 438), (10, 438), (10, 466), (9.6, 466.4), (9.6, 473), (8.8, 473.8), (0, 473.8)], nseg(42))
    post = cut(post, [T(place_matrix(p), cyl(3.15, -1, 20)) for p in pf] + [T(place_matrix(p), cyl(5.3, 4.2, 20)) for p in pf] + [ring(16, 25, 410, 427) - union([rotz(box(12, 3, 40, 0, (21, 0, 425)), 22.5 + 45 * k) for k in range(8)])])
    P.append(P_("gimbal_post", "Gimbal post", "Carries the whole push of the engine from the cone into the ball joint.", NI, thin(post, 2600), up(44), ["cone"]))
    P += bolts("gpost_bolt", "Gimbal post bolt", "Holds the gimbal post down on the thrust cone.", [p + [0, 0, 4.2] for p in pf], (0, 0, 1), 6, 15, up(44), ["gimbal_post"], head="socket", wash=False)
    M = np.eye(4); M[:3, 3] = c
    pin = T(M, ycyl(4, -60, 60)); ball = ball_race(RB, 14, 10).translate(c) - pin
    P.append(P_("gimbal_ball", "Gimbal ball", "Polished ball that lets the engine tilt in every direction.", BRG, ball, up(70), ["gimbal_post"]))
    gn = T(place_matrix((0, 0, 466)), (rev([(0, 0), (13, 0), (13.4, 0.5), (13.4, 6), (12.8, 6.8), (0, 6.8)], 40) - cyl(10, -1, 9) - union([rotz(box(8, 3, 4, 0, (13, 0, 6.5)), 60 * k) for k in range(6)]))) + ring(9.6, 12, 466, 471)
    P.append(P_("gimbal_nut", "Gimbal ball nut", "Slotted nut that keeps the ball seated on its post.", BOLT, gn - cyl(9.6, 460, 480), up(92), ["gimbal_ball", "gimbal_post"]))
    for i, s in enumerate((1, -1)):
        key = rev([(0, 0), (3.9, 0), (4, 0.1), (4, 12.5), (3.4, 13.1), (0, 13.1)], nseg(4)); P.append(P_(f"gimbal_key{i+1}", f"Anti-twist pin {i+1}", "Slides in a slot of the housing so the engine can tilt but not spin about its own axis.", BRG, T(place_matrix((0, s * 14.0, GZ), (0, s, 0)), key), (0, s * 60, 70), ["gimbal_ball"]))
    gz = lambda z: math.sqrt(RL ** 2 - z ** 2); keyslot = T(M, box(8, 80, 21, 0))
    lin = (sphere_solid(RL) - sphere_solid(RB)).translate(c); a, b = GZ - 11.5, GZ + 13.5
    P.append(P_("liner_up", "Upper bearing liner", "Slippery layer the ball slides on while it pushes the vehicle.", PTFE, one((lin ^ cyl(40, GZ, b)) - keyslot), up(108), ["gimbal_ball"]))
    P.append(P_("liner_lo", "Lower bearing liner", "Slippery layer that holds the ball when the engine hangs from it.", PTFE, one((lin ^ cyl(40, a, GZ)) - keyslot), up(58), ["gimbal_ball"]))
    ballv = sphere_solid(RL).translate(c)
    hs = rev([(0, GZ), (33.4, GZ), (RH, GZ + 0.6), (RH, 464), (35.5, 467), (43, 472.5), (45, 474.5), (45, 483.4), (44.4, 484), (0, 484)], nseg(42))
    hs = cut(hs, [ballv ^ cyl(40, 400, b), cyl(gz(13.5), b - 0.01, 478.5), cyl(12, 470, 490), keyslot ^ cyl(27.3, 400, 500)] + [cyl(2.65, 440, 470).translate(tuple(p)) for p in rb] + [cyl(4.6, 463, 490).translate(tuple(p)) for p in rb] + [cyl(3, 473, 490).translate(tuple(p)) for p in tb])
    fl = union([hs] + [rotz(prism([(33, -2), (44, -2), (44, 2), (33, 2)], 455, 476), 45 * k + 22.5) ^ rev([(0, 455), (33.5, 455), (44, 474), (44, 477), (0, 477)], 144) for k in range(8)])
    fl = cut(fl, [cyl(4.6, 463, 490).translate(tuple(p)) for p in rb] + [cyl(2.65, 440, 470).translate(tuple(p)) for p in rb])
    P.append(P_("gimbal_socket", "Gimbal socket", "Cup on the vehicle side that takes the push of the ball.", TI, thin(one(fl), 2900), up(126), ["liner_up"]))
    rt = rev([(0, 437.8), (21.6, 437.8), (22.4, 438.4), (31, 441.6), (31.2, 442), (31.2, 446.2), (30.4, 446.8), (30.4, 449.2), (31.2, 449.8), (33.4, 450.2), (RH, 450.8), (RH, GZ - 0.6), (33.4, GZ), (0, GZ)], nseg(42))
    rt = cut(rt, [ballv ^ cyl(40, a, 500), cyl(gz(11.5), a - 1, a + 0.01), cyl(gz(11.5) + 3.2, 430, a - 0.9, r2=gz(11.5)), keyslot ^ cyl(27.3, 400, 500)] + [cyl(2.5, 440, 460).translate(tuple(p)) for p in rb])
    P.append(P_("gimbal_retainer", "Ball retainer ring", "Holds the ball in the socket when the engine hangs or is shaken.", NI, thin(one(rt), 2500), up(28), ["liner_lo", "gimbal_socket"]))
    P += bolts("gret_bolt", "Ball retainer bolt", "Clamps the retainer ring to the socket round the ball.", [p + [0, 0, 463] for p in rb], (0, 0, 1), 5, 20, up(126), ["gimbal_socket"], head="socket", wash=False)
    # boot
    ln = np.array([(31.2, 449.0), (31.2, 443.6), (33.2, 442.2), (37.4, 442.4), (38.2, 440.6), (36.6, 439.0), (38.6, 437.6), (42.6, 438.0), (44.6, 436.2), (43.6, 434.2), (42.0, 432.6), (42.0, 426.0)]); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ln, axis=0), axis=1))]
    out = L.offset(ln, -1.0); out[0] = ln[0] + [1, 0]; out[-1] = ln[-1] + [1, 0]; bt = rev([tuple(q) for q in ln] + [tuple(q) for q in out[::-1]], nseg(42))
    P.append(P_("gimbal_boot", "Gimbal boot", "Folded sleeve that keeps dust and ice out of the ball joint.", PTFE, thin(bt, 2700), up(36), ["gimbal_retainer", "gimbal_post"]))
    for i, (r, z, nm) in enumerate(((32.2, 447.6, "Upper"), (43.0, 429.0, "Lower"))):
        w = ring(r, r + 0.7, z - 1.4, z + 1.4) + T(place_matrix(polar(r + 0.4, 250, z), radial(250), up=Z3), box(3.4, 9, 4, 0.5, (0, 0, 1.9))) - cyl(r, 400, 500)
        P.append(P_(f"boot_band{i+1}", f"{nm} boot band", "Thin steel band that clamps the boot in place.", SS, w, up(30 + 12 * (1 - i)), ["gimbal_boot"]))
    return P, tb

# ================================================================== vehicle-side frame
FT = 500.0; R_ACT_UP, Z_ACT_UP = 128.0, 474.0; R_ACT_LO, Z_ACT_LO = 139.0, 262.0
CLAMP_Z = 499.0; PIPE_R = flange_size(44)["od_tube"] / 2
VEH = [(45, 154), (135, 154), (222, 138), (318, 138)]                                   # vehicle pick-ups: azimuth, radius
CLX = 38.0                                                                               # clamp joint face, distance from the pipe axis towards the engine
def frame(tb):
    pol = lambda a, r: polar(r, a)[:2]; hub = (0, 0); solids, cells = [circ(0, 0, 47, 72)], []
    arms = [(45, 154, 34, 20), (135, 154, 34, 20), (222, 138, 30, 18), (318, 138, 30, 18)]
    for a, r, w0, w1 in arms: solids += [bar(pol(a, 30), pol(a, r), w0, w1), circ(*pol(a, r), 14.5, 64)]
    solids += [rotz2(rect(30, 34, 6, R_ACT_UP, 0), a) for a in (45, 135)]
    br = []
    for s in (1, -1):
        j = 166 - CLX; pad = rect(9, 54, 1.0, s * (j - 4.5), 0); solids.append(pad)
        e1, e2 = (s * (j - 5), 10), (s * (j - 5), -10); b1, b2 = pol(45 if s > 0 else 135, 118), pol(318 if s > 0 else 222, 112); br += [(b1, e1), (b2, e2)]; solids += [bar(b1, e1, 12, 11), bar(b2, e2, 12, 11), bar(pol(90 - s * 90, 40), (s * (j - 5), 0), 16, 9)]; br.append((pol(90 - s * 90, 47), (s * (j - 8), 0)))
    out = soften(cadd(solids), 9, 1.5); hole = [circ(0, 0, 24, 64)] + [circ(*q[:2], 3.15, 24) for q in tb]
    # triangular truss windows along the four arms, right through
    for a, r, w0, w1 in arms:
        r0, r1 = 53, (R_ACT_UP - 19 if a in (45, 135) else r - 17); n = 4; w = lambda x: (w0 + (w1 - w0) * (x - 30) / (r - 30)) / 2 - 3.2; x = np.linspace(r0, r1, n + 1)
        for i in range(n):
            s = 1 if i % 2 else -1; q = np.array([(x[i] - 6, -s * w(x[i])), (x[i + 1] + 6, -s * w(x[i + 1])), ((x[i] + x[i + 1]) / 2, s * w((x[i] + x[i + 1]) / 2) * 1.0)]); q[:, 0] = np.clip(q[:, 0], r0 - 2, r1 + 2)
            t = cs(q if s > 0 else q[::-1]).offset(-1.5, JoinType.Miter).offset(-1.6, JoinType.Miter).offset(1.6, JoinType.Round, 2.0, 24); cells.append(rotz2(t, a))
    body = cham_prism(csub(out, hole + cells), 486, FT, 0.8, 0.8, 0.08)
    # depth tapers towards the tips; hub stands down onto the socket
    body = body - rev([(58, 480), (58, 486), (112, 489.5), (300, 489.5), (300, 480)], 72)
    body = body + (cham_prism(csub(circ(0, 0, 45, 72), [circ(0, 0, 24, 64)]), 484, 492, 0.6, 0)); sub = [cyl(3.15, 480, 510).translate((*q[:2], 0)) for q in tb] + [cyl(7.0, 494.6, 510).translate((*q[:2], 0)) for q in tb]
    # I-section: channels in top and bottom of the side braces, plus round windows in the web
    for p, q in br:
        p, q = np.asarray(p, float), np.asarray(q, float); u = (q - p) / np.linalg.norm(q - p); l = np.linalg.norm(q - p); c = bar(p + u * 9, q - u * 8, 5.4); sub += [cham_prism(c, 497, FT + 1, 0, 0, .08), cham_prism(c, 480, 492, 0, 0, .08)] + [cyl(2.1, 480, 510, n=14).translate((*(p + u * f), 0)) for f in np.arange(15, l - 11, 13.0)]
    # actuator forks under the back arms, vehicle pads
    add = []
    for a in (45, 135):
        M = act_up_M(a); m = cham_prism(cadd([circ(0, 0, 14), rect(28, 24, 0, 0, 13)]), 8, 14.5, 0.7, 0.7).rotate((90, 0, 0)); add += [T(M, m), T(M, m.mirror((0, 1, 0)))]
        sub += [T(M, ycyl(5, -40, 40)), T(M, box(40, 16, 40, 0, (0, 0, -3.5)))]
    for a, r in VEH: p = polar(r, a); add.append(cham_prism(circ(p[0], p[1], 12.5, 64), 487, FT + 1.2, 0.8, 0.8)); sub.append(cyl(4.2, 470, 520).translate(tuple(p)))
    for s in (1, -1): add.append(cham_prism(rect(9, 54, 1, s * (166 - CLX - 4.5), 0), 488, 504, 0.6, 0.6)); sub += [T(place_matrix((s * (166 - CLX), y, CLAMP_Z), (s, 0, 0)), cyl(2.65, -20, 5)) for y in (-21, 21)] + [T(place_matrix((s * (166 - CLX - 9), y, CLAMP_Z), (s, 0, 0)), cyl(6.3, -14, 0)) for y in (-21, 21)]
    sub += [box(20, 80, 40, 0, (s * (166 - CLX + 10), 0, 497)) for s in (1, -1)]
    for a in (247.5, 67.5): sub.append(cyl(2.5, 480, 510).translate(tuple(polar(36, a))))
    m = cut(union([body] + add), sub); return thin(one(m), 8600)
def rotz2(c, a): return c.rotate(float(a))
def act_ends(a): return polar(R_ACT_LO, a, Z_ACT_LO), polar(R_ACT_UP, a, Z_ACT_UP)
def act_up_M(a): return place_matrix(polar(R_ACT_UP, a, Z_ACT_UP), Z3, up=radial(a))

# ================================================================== rod ends and tie rods
def rod_end(R, half, bore, ro, w, shank_r, length):
    """Eye with a spherical seat (centre at the origin, eye axis local Y) and a threaded shank along +Z up to length."""
    m = rev([(0, ro * 0.55), (w * 0.62, ro * 0.55), (shank_r + 0.4, ro + 3), (shank_r, ro + 4), (shank_r, length - 0.8), (shank_r - 0.8, length), (0, length)], nseg(shank_r))
    e = cham_prism(circ(0, 0, ro), -w / 2, w / 2, 0.8, 0.8).rotate((-90, 0, 0))
    return m + e - sphere_solid(R).rotate((-90, 0, 0))
def race_y(R, half, bore): return ball_race(R, half, bore).rotate((-90, 0, 0))
def hexnut(r, bore, h): a = np.radians(np.arange(6) * 60); return (prism(np.c_[r * np.cos(a), r * np.sin(a)], 0, h) ^ rev([(0, 0), (r * 0.88, 0), (r * 1.01, h * 0.2), (r * 1.01, h * 0.8), (r * 0.88, h), (0, h)], 40)) - cyl(bore, -1, h + 1)
def tie_rod(id, plain, fn, A, B, axis, base, own):
    """Adjustable tie rod with a ball end at each end. A on the cone, B on the other part; own = (part at A, part at B)."""
    P = []; base = np.asarray(base, float); u = unit(B - A); ln = np.linalg.norm(B - A); w = 7.0; hx = 7.4
    s = 25.0; sh = 33; body = rev([(0, s), (5.2, s), (6.2, s + 1), (6.2, s + 6), (7.4, s + 9), (7.4, ln - s - 9), (6.2, ln - s - 6), (6.2, ln - s - 1), (5.2, ln - s), (0, ln - s)], 40); m = ln / 2; a = np.radians(np.arange(6) * 60)
    body = (body - cyl(20, m - 6, m + 6)) + (prism(np.c_[8.2 * np.cos(a), 8.2 * np.sin(a)], m - 6.4, m + 6.4) ^ ccyl(8.0, m - 6.4, m + 6.4, 0.8)); body = body - cyl(4, s - 1, sh + 1.5) - cyl(4, ln - sh - 1.5, ln - s + 1) - ycyl(1.5, -20, 20, 0, m)
    MA, MB = place_matrix(A, u, up=np.cross(axis, u)), place_matrix(B, -u, up=np.cross(axis, -u))
    P.append(P_(id + "_body", plain + " turnbuckle", "Turning this sleeve makes the tie rod longer or shorter.", AL, inst(f"tierod_{ln:.2f}", lambda: body, MA), base, [id + "_nut1", id + "_nut2"]))
    for i, (M, o, c) in enumerate(((MA, own[0], A), (MB, own[1], B))):
        e = base + (-u if i == 0 else u) * 12; n = i + 1
        P.append(P_(f"{id}_end{n}", f"{plain} rod end {n}", fn, NI, inst(f"rodend8_{sh}", lambda: rod_end(7, 5, 4, 10.5, w, 4, sh), M), e, [f"{id}_race{n}"]))
        P.append(P_(f"{id}_race{n}", f"{plain} rod end ball {n}", "Small ball that lets the rod end swivel in every direction.", BRG, inst("race8", lambda: race_y(7, 5, 4), M), e * 1.0 + unit(axis) * 14, [o]))
        P.append(P_(f"{id}_nut{n}", f"{plain} lock nut {n}", "Locks the length of the tie rod.", BOLT, inst("jam8", lambda: hexnut(7.2, 4, 4.0), M @ place_matrix((0, 0, 21.0))), e * 1.0, [f"{id}_end{n}"]))
        P += clevis_pin(f"{id}_pin{n}", f"{plain} hinge pin {n}", c, axis, 4, 9.2, e, [o, f"{id}_race{n}"], pull=16, spin=_rnd.uniform(0, 360))
    return P

# ================================================================== electric gimbal actuator, local frame: Z from the cone pivot (0) to the frame pivot (LA), X outwards
LA = float(np.linalg.norm(act_ends(45)[1] - act_ends(45)[0])); MX = 53.0
Z_BR = 142.0; Z_CASE = 158.0; Z_LID = 180.0
def helix_cut(rp, rb, z0, z1, lead, n=30, k=8):
    m = int((z1 - z0) / lead * n) + 1; t = np.arange(m) * 2 * np.pi / n; a = np.arange(k) * 2 * np.pi / k; S = []
    for i, q in enumerate(t): r = rp + rb * np.cos(a); S.append(np.stack([r * math.cos(q), r * math.sin(q), z0 + lead * q / (2 * np.pi) + rb * np.sin(a)], 1))
    return loft_pts(S)
def gear(n, m, z0, z1, bore, phase=0.0, web=True):
    rp = m * n / 2; ra, rf = rp + 0.85 * m, rp - 1.15 * m; p = 2 * np.pi / n; q = []
    for k in range(n):
        for f, r in ((-0.36, rf), (-0.235, rp), (-0.12, ra), (0.12, ra), (0.235, rp), (0.36, rf)): t = (k + f) * p + math.radians(phase); q.append((r * math.cos(t), r * math.sin(t)))
    g = cham_prism(cs(q), z0, z1, 0, 0.5, 0.01) - cyl(bore, z0 - 1, z1 + 1)
    if web and rf - bore > 12: g = g - ring(bore + 4, rf - 3, z1 - 3, z1 + 1) - ring(bore + 4, rf - 3, z0 - 1, z0 + 3) - union([cyl(3.2, z0 - 1, z1 + 1, n=32).translate(tuple(polar((bore + rf) / 2 + 0.5, 60 * k))) for k in range(6)])
    return g
RP, RB_ = 8.2, 1.7; LEAD = 6.0; NUT0, NUT1 = 98.0, 126.0
def actuator(k, side, az):
    lo, hi = act_ends(az); M = place_matrix(lo, hi - lo, up=radial(az)); P = []; ee = radial(az) * 70 + Z3 * 20; ax = unit(hi - lo); ox, oy = dirn(M, (1, 0, 0)), dirn(M, (0, 1, 0)); i_ = f"act{k}_"; nm = f"{side} actuator"
    def add(id, name, fn, mat, key, make, e=(0, 0, 0), touches=(), m=None): P.append(P_(i_ + id, f"{nm} {name}", fn, mat, inst("act_" + key, make, M if m is None else M @ m), ee + np.asarray(e, float), [t if t.startswith("=") else i_ + t for t in touches]))
    studs = [polar(37.5, a) for a in (72, 120, 160, 200, 240, 288)] + [np.array([MX, 0, 0]) + polar(30.5, a) for a in (-50, 0, 50)]; hb = [polar(25.6, a) for a in (45, 135, 225, 315)]
    case_o = lambda d: soften(cadd([CrossSection.batch_hull([circ(0, 0, 35, 48), circ(MX, 0, 28.4, 48)])] + [circ(p[0], p[1], 4.6) for p in studs]), 5)
    # ---- lower end, rod
    add("eye_lo", "lower rod end", "Joins the actuator to the thrust cone and swivels as the engine tilts.", NI, "eye", lambda: rod_end(10, 8, 5, 15, 11, 7, 44), -ax * 60, ["race_lo", "jam"])
    add("race_lo", "lower rod end ball", "Ball inside the rod end that takes up small angles.", BRG, "race", lambda: race_y(10, 8, 5), -ax * 60 + oy * 26, ["eye_lo", "=st_act%d_bracket" % k])
    add("jam", "lock nut", "Locks the length setting of the actuator.", BOLT, "jam", lambda: hexnut(11.5, 7, 6), -ax * 50, ["eye_lo", "rod"], place_matrix((0, 0, 24)))
    def rod(): 
        m = rev([(7, 30), (10.4, 30), (11, 30.6), (11, NUT0 - 6), (12.5, NUT0 - 4.5), (16.6, NUT0 - 4.5), (17, NUT0 - 4.1), (17, NUT0), (12.5, NUT0), (12.5, NUT0 + 8), (11.8, NUT0 + 8.6), (9.4, NUT0 + 8.6), (9.4, 50), (7, 47)], 48); fl = union([box(5, 26, 8, 0, (s * 12.5, 0, 36)) for s in (1, -1)]); return m - fl
    add("rod", "push rod", "Hollow rod that slides in and out to tilt the engine.", NI, "rod", rod, -ax * 34, ["eye_lo", "nut"])
    # ---- housing
    def housing():
        m = rev([(18, 74), (20.5, 74), (21.4, 75), (21.4, 80), (24, 80.6), (24, 85.4), (21.4, 86), (21.4, 128), (23, 131), (23, 137), (21.4, 139), (21.4, Z_CASE - 7), (22.4, Z_CASE - 6), (28.6, Z_CASE - 6), (29.4, Z_CASE - 5.2), (29.4, Z_CASE), (17, Z_CASE), (17, Z_BR), (14, Z_BR), (14, Z_BR - 4), (18, Z_BR - 5)], 48)
        ribs = union([rotz(prism([(20.8, -1.1), (23.2, -1.1), (23.2, 1.1), (20.8, 1.1)], 85, 131), a) for a in range(20, 360, 32)]); m = m + ribs + (box(9, 11, 30, 1, (-23, 0, 104)) - cyl(20, 80, 130)) - box(4, 5, 60, 0, (0, 17.6, 105))
        return m - union([cyl(2.15, 140, 170, n=14).translate(tuple(p)) for p in hb])
    add("housing", "ball screw housing", "Stiff tube that holds the screw, its nut and its thrust bearing in line.", AL, "housing", lambda: thin(housing(), 1900), (0, 0, 0), ["case"])
    add("nose", "nose bush", "Slippery bush that guides the push rod.", "Nickel-copper alloy K-500", "nose", lambda: rev([(11, 62), (15, 62), (18, 65), (19.6, 65), (20, 65.4), (20, 73.6), (19.6, 74), (18, 74), (18, 84), (17.4, 84.6), (11, 84.6), (11, 71), (13, 71), (13, 66), (11, 66)], 48) - ycyl(1.5, 15, 30, 0, 69.5), -ax * 20, ["housing", "rod"])
    add("wiper", "wiper ring", "Scrapes frost and dust off the push rod.", PTFE, "wiper", lambda: ring(11, 13, 66, 71), -ax * 27, ["nose", "rod"])
    # ---- screw, nut, balls
    zs0, zs1 = 58.0, Z_BR - 8; hz0 = 63.0
    def screw():
        m = rev([(0, zs0), (6.4, zs0), (7.4, zs0 + 1), (7.4, zs1), (10.5, zs1 + 1), (10.5, Z_BR - 0.2), (8, Z_BR - 0.2), (8, Z_CASE - 1), (7, Z_CASE - 1), (7, 176), (6.4, 176.6), (0, 176.6)], 32); return m - helix_cut(RP, RB_, hz0, zs1 - 1, LEAD) - cyl(1.5, zs0 - 1, zs0 + 8, r2=0.2, n=14)
    add("screw", "ball screw", "Threaded shaft whose turning pushes the nut along.", BRG, "screw", lambda: thin(screw(), 3300), ax * 6, ["gear_big"])
    def nut_():
        m = rev([(9.0, NUT0), (17, NUT0), (17.6, NUT0 + 0.6), (17.6, NUT1 - 0.6), (17, NUT1), (9.0, NUT1)], 48) - cyl(12.5, NUT0 - 1, NUT0 + 8.6 + .01, n=64); hz = hz0 + LEAD * 7
        return m - helix_cut(RP, RB_, hz - LEAD, hz + LEAD * 4, LEAD) - box(4, 5, 16, 0, (0, 17.6, 112))
    add("nut", "ball nut", "Rides on the balls and turns rotation into push.", NI, "nut", lambda: thin(nut_(), 1600), -ax * 12, ["rod"])
    add("key", "sliding key", "Runs in a slot of the housing so the nut cannot spin.", BRG, "key", lambda: box(4, 5, 16, 0, (0, 17.6, 112)), -ax * 12 + oy * 24, ["nut", "housing"])
    nb = 30; per = 10                      # balls sit exactly on the facets of the groove
    for j in range(nb):
        t = 360.0 / per * j; z = hz0 + LEAD * 7 + LEAD * 0.5 + LEAD * j / per; q = polar(RP, t + 180, z)
        if z > NUT1 - 2: break
        P.append(P_(f"{i_}ball{j+1:02d}", f"{nm} screw ball {j+1}", "Rolls between screw and nut so there is almost no friction.", BRG, inst("act_ball", lambda: sphere_solid(RB_, 16), M @ place_matrix(q, radial(t + 180))), ee - ax * 6 + dirn(M, radial(t + 180)) * 26, []))
    # ---- thrust bearing
    z0, z1 = Z_BR, Z_CASE; zm = (z0 + z1) / 2; tor = lambda: torus(12.5, 3.2, zm, 0, 48)
    add("brg_out", "thrust bearing outer ring", "Outer track of the bearing that takes the push of the screw.", BRG, "bo", lambda: ring(14.4, 17, z0, z1) - tor(), ax * 16, ["housing"])
    add("brg_in", "thrust bearing inner ring", "Inner track, turns with the screw.", BRG, "bi", lambda: ring(8, 10.6, z0 - 0.2, z1 - 0.2) - tor(), ax * 26, ["screw"])
    for j in range(10): t = 36.0 * j; P.append(P_(f"{i_}bball{j+1:02d}", f"{nm} thrust bearing ball {j+1}", "Carries the push between the two bearing rings.", BRG, inst("act_bball", lambda: sphere_solid(3.2, 20), M @ place_matrix(polar(12.5, t, zm), radial(t))), ee + ax * 21, [i_ + "brg_out"]))
    P.extend(bolts(i_ + "hbolt", f"{nm} housing bolt", "Holds the screw housing on the gear case.", [at(M, p + [0, 0, Z_CASE - 6]) for p in hb], -ax, 4, 9.5, ee + ax * 10, [i_ + "housing"], pull=20, wash=False))
    # ---- gearbox
    def case():
        m = cham_prism(case_o(0), Z_CASE, Z_LID, 0.8, 0) - cham_prism(CrossSection.batch_hull([circ(0, 0, 32.2, 48), circ(MX, 0, 25.6, 48)]), Z_CASE + 4, Z_LID + 1, 0, 0)
        return m - cyl(8.6, 150, 170) - cyl(9, 150, 170).translate((MX, 0, 0)) - union([cyl(2, 160, 190, n=nseg(2)).translate(tuple(p)) for p in studs]) - union([cyl(2, 150, 170, n=nseg(2)).translate(tuple(p)) for p in hb])
    add("case", "gear case", "Holds the gears that link the motor to the screw.", AL, "case", lambda: thin(case(), 1700), ax * 30, ["housing", "lid"])
    n1, n2 = 36, 28; mod = 2 * MX / (n1 + n2)
    add("gear_big", "large gear", "Turns the screw slowly and strongly.", NI, "g1", lambda: thin(gear(n1, mod, 164, 174, 7), 1900), ax * 44, ["screw"])
    add("gear_small", "small gear", "Driven by the motor, turns the large gear.", NI, "g2", lambda: thin(gear(n2, mod, 163.6, 174.4, 5, 360 / n2 / 2), 1600).translate((MX, 0, 0)), ax * 44 + ox * 14, ["shaft"])
    add("gear_nut", "large gear nut", "Keeps the large gear on the screw.", BOLT, "gn", lambda: hexnut(11, 7, 2.4).translate((0, 0, 174)), ax * 54, ["gear_big"])
    def lid():
        h = LA; m = cham_prism(case_o(0), Z_LID, Z_LID + 6, 0.0, 0.8); eye = cham_prism(circ(0, 0, 15), -5.5, 5.5, 0.8, 0.8).rotate((-90, 0, 0)).translate((0, 0, h)); s = Z_LID + 5
        web = cham_prism(cs([(-26, s), (26, s), (17, s + 7), (13.6, h - 5), (-13.6, h - 5), (-17, s + 7)]), -5.5, 5.5, 0.6, 0.6).rotate((90, 0, 0)); cr = Manifold.hull_points(np.array([(x, y, z) for x in (-3.4, 3.4) for y, z in ((-24, s), (24, s), (-5.4, s + 14), (5.4, s + 14))], float))
        m = union([m, eye, web, cr, rev([(0, s), (13, s), (13, s + 1.6), (11, s + 3), (0, s + 3)], 48).translate((MX, 0, 0))]); 
        return cut(m, [sphere_solid(10).rotate((-90, 0, 0)).translate((0, 0, h)), cyl(8.6, Z_LID - 1, Z_LID + 2.5), cyl(9, Z_LID - 1, Z_LID + 5).translate((MX, 0, 0))] + [cyl(2.15, 150, 210, n=14).translate(tuple(p)) for p in studs] + [ycyl(2.6, -20, 20, x, s + 6.4) for x in (-11.5, 11.5)])
    add("lid", "gear case lid", "Closes the gear case and carries the upper pivot eye.", AL, "lid", lambda: thin(lid(), 2400), ax * 62, ["case", "race_up"])
    add("race_up", "upper pivot ball", "Ball in the upper eye that takes up small angles.", BRG, "race", lambda: race_y(10, 8, 5), ax * 62 + oy * 26, ["=st_frame"], place_matrix((0, 0, LA), (0, 0, 1)))
    P.extend(bolts(i_ + "lid_bolt", f"{nm} lid bolt", "Holds the gear case together.", [at(M, p + [0, 0, Z_LID + 6]) for p in studs], ax, 4, 26, ee + ax * 62, [i_ + "lid"], pull=22))
    # ---- motor
    X = np.eye(4); X[0, 3] = MX; m0, m1 = 92.0, Z_CASE
    def mhouse():
        m = rev([(16.5, m0), (19, m0), (19.6, m0 + .6), (19.6, m0 + 8), (17.9, m0 + 9), (17.9, m1 - 9), (21, m1 - 7), (22.4, m1 - 6), (22.4, m1 - 0.4), (22, m1), (16.5, m1)], 48); fins = union([ring(17.4, 20.6, z, z + 1.7) for z in np.arange(m0 + 11, m1 - 11, 4.4)]); return m + (fins - box(60, 7, 60, 0, (0, 0, 125))) + box(5, 9, 40, 0.8, (18.6, 0, 124)) - cyl(16.5, 80, 170)
    add("motor", "motor housing", "Finned shell that carries away the heat of the electric motor.", BLK, "mh", lambda: thin(mhouse(), 2800), ox * 34, ["case"], X)
    def stator(): return union([ring(13.8, 16.5, 104, 146)] + [rotz(prism([(10.4, -1.3), (14.2, -1.3), (14.2, 1.3), (10.4, 1.3)], 104, 146) + prism([(10.2, -2.0), (11.6, -2.0), (11.6, 2.0), (10.2, 2.0)], 104, 146), 40 * k) for k in range(9)])
    add("stator", "motor iron core", "Stack of iron teeth that guides the magnetic field.", "Magnet steel", "stator", stator, ox * 48 - ax * 10, ["motor"], X)
    for j in range(9): add(f"coil{j+1}", f"motor winding {j+1}", "Copper coil that makes the turning magnetic field.", "Copper wire", "coil", lambda: coil_solid(), ox * 60 - ax * 20 + dirn(M, radial(40 * j)) * 14, ["stator"], X @ rot4(40 * j))
    add("rotor", "motor magnet rotor", "Magnets on the shaft that follow the turning field.", "Silver-plated nickel alloy", "rotor", lambda: ring(5, 9.7, 105, 145) - union([rotz(box(4, 0.9, 60, 0, (9.6, 0, 125)), 45 * k) for k in range(8)]), ox * 48 - ax * 40, ["shaft"], X)
    add("shaft", "motor shaft", "Carries the turning force from the rotor to the small gear.", NI, "mshaft", lambda: rev([(0, 91), (4.6, 91), (5, 91.4), (5, 176.6), (4.6, 177), (0, 177)], 32), ox * 48 + ax * 16, ["rotor"], X)
    for j, (z, t) in enumerate(((93, "rear"), (150, "front"))): add(f"mbrg{j+1}", f"motor {t} bearing", "Keeps the motor shaft centred.", BRG, "mb", lambda: ring(5, 7.4, 0, 6) + ring(9.6, 12, 0, 6) + torus(8.5, 2.2, 3, 0, 48) , ox * 48 + ax * (-50 if j == 0 else 24), ["shaft"], X @ place_matrix((0, 0, z)))
    add("mend1", "motor rear shield", "Holds the rear motor bearing.", BLK, "ms", lambda: ring(12, 16.5, 0, 6), ox * 48 - ax * 56, ["motor", "mbrg1"], X @ place_matrix((0, 0, 93)))
    add("mend2", "motor front shield", "Holds the front motor bearing.", BLK, "ms", lambda: ring(12, 16.5, 0, 6), ox * 48 + ax * 30, ["motor", "mbrg2"], X @ place_matrix((0, 0, 150)))
    add("cover", "motor rear cover", "Closes the motor and carries its plug socket.", BLK, "mc", lambda: rev([(0, 85), (12, 85), (17, 87), (19, 89.5), (19.6, 90.2), (19.6, m0), (16.5, m0), (15, 89.5), (0, 87.5)], 48), ox * 34 - ax * 66, ["motor"], X)
    con = lambda r, h: union([rev([(0, 0), (r + 2.6, 0), (r + 3, .4), (r + 3, 2.4), (r, 2.8), (r, h * .55), (r + 1, h * .55 + .6), (r + 1, h - 1), (r + .4, h), (r - 1.2, h), (r - 1.2, h - 6), (0, h - 6)], 32)] + [rotz(box(1.0, 1.4, h * .4, 0, (r + 1, 0, h * .75)), 30 * q) for q in range(12)] + [cyl(0.6, h - 6.2, h - 1.5, n=12).translate(tuple(polar(r * .5, 72 * q))) for q in range(5)])
    add("plug1", "motor plug socket", "Where the power cable of the motor plugs in.", SS, "con9", lambda: con(8, 16), ox * 34 - ax * 90, ["cover"], X @ place_matrix((0, 0, 85), (0, 0, -1)))
    add("plug2", "position plug socket", "Where the position signal cable plugs in.", SS, "con6", lambda: con(5, 13), ox * 20 + ax * 80, ["lid"], place_matrix((MX, 0, Z_LID + 8), (0, 0, 1)))
    # ---- position sensor on the inboard side
    add("lvdt", "position sensor", "Measures how far the push rod is out.", SS, "lvdt", lambda: rev([(0, 84), (4.6, 84), (5, 84.4), (5, 126), (4, 127), (4, 131), (0, 131)], 32), -ox * 26, ["lvdt_clip"], place_matrix((-33.5, 0, 0)))
    add("lvdt_clip", "position sensor clamp", "Clamps the position sensor to the housing.", AL, "lclip", lambda: (cham_prism(csub(soften(cadd([circ(0, 0, 8), rect(9, 11, 0.5, 5 - .5, 0)]), 2), [circ(0, 0, 5)]) ^ rect(40, 40, 0, -20 + 6, 0), -12, 12, 0.6, 0.6) - cyl(20, -5, 5)).translate((0, 0, 104)) + box(3, 11, 12, 0, (4.5, 0, 104)) - cyl(5, 80, 130), -ox * 14, ["housing"], place_matrix((-33.5, 0, 0)))
    return P
def rot4(a): M = np.eye(4); c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); M[:2, :2] = [[c, -s], [s, c]]; return M
def coil_solid():
    """One winding round a stator tooth: rounded block with a slot for the tooth, fine ribs like wound wire."""
    o = Manifold.hull_points(np.array([(x, y, z) for x, w in ((11.65, 2.9), (13.75, 4.1)) for y in (-w, w) for z in (101.4, 148.6)], float)); m = o + union([Manifold.hull_points(np.array([(x + .0, y, z) for x, w in ((12.0, 3.2), (12.4, 3.4)) for y in (-w, w) for z in (100.9, 149.1)], float))]); m = m - box(6, 2.6, 42, 0, (12.5, 0, 125)); return m ^ cyl(13.8, 90, 160)

# ================================================================== brackets between cone and neighbours
def pad_holes(p): return [(sx * (p["h"] - 14) / 2, sy * (p["w"] - 14) / 2) for sx in (-1, 1) for sy in (-1, 1)]
def pad_mat(p): return place_matrix(p["pos"], p["dir"], up=Z3)                              # X up, Y sideways, Z off the pad
PL = {"FTP": "Methane pump", "OTP": "Oxygen pump", "MFV": "Methane valve", "MOV": "Oxygen valve", "TBV": "Bypass valve"}
def pump_brackets():
    P = []; cx = {"FTP": (-90, 0, 0), "OTP": (90, 0, 0)}
    def lower():
        p = L.PADS["FTP_LO"]; f = cham_prism(rect(30, 44, 4), 0, 6, 0.6, 0.6); t = cham_prism(csub(soften(cadd([rect(28, 36, 5, 0, 18), rect(30, 7, 0, 0, 4)]), 3), [circ(0, 11.5, 4.6), circ(-8, 24, 3.15), circ(8, 24, 3.15)]), -7, 7, 0.7, 0.7)
        t = t.rotate((90, 0, 0)); g = Manifold.hull_points(np.array([(x, y, z) for x in (-1.2, 1.2) for y, z in ((-20, 5), (20, 5), (-6, 13.4), (6, 13.4))], float))
        return cut(union([f, t, g]), [cyl(3.15, -1, 8).translate((x, y, 0)) for x, y in pad_holes(p)] + [cyl(6.4, 6, 40).translate((x, y, 0)) for x, y in pad_holes(p)] + [ycyl(4.6, -30, 30, 0, 11.5), ycyl(3.15, -30, 30, -8, 24), ycyl(3.15, -30, 30, 8, 24)])
    def upper():
        p = L.PADS["FTP_UP"]; f = cham_prism(rect(30, 44, 4), 0, 6, 0.6, 0.6); w = 8.2
        b = cham_prism(rect(32, 24, 2.5, 0, 12.5), -w, w, 0.7, 0.7).rotate((90, 0, 0)); b = b + ccyl(w, -16, 16, 0.8).rotate((0, 90, 0)).translate((0, 0, 20)); m = union([f, b])
        sl = [union([cyl(11.6, z - 5, z + 5), box(50, 60, 10, 0, (25, 0, z))]) for z in (7, -7)]                                   # slots for the two rod eyes, in a frame with Z = world up
        R = place_matrix((0, 0, 20), (1, 0, 0), up=(0, 0, 1)); return cut(m, [T(R, q) for q in sl] + [T(R, cyl(4, -40, 40))] + [cyl(3.15, -1, 8).translate((x, y, 0)) for x, y in pad_holes(p)] + [cyl(6.3, 6, 40).translate((x, y, 0)) for x, y in pad_holes(p)])
    for k in ("FTP", "OTP"):
        n = PL[k]; e = np.array(cx[k], float); p, q = L.PADS[k + "_LO"], L.PADS[k + "_UP"]; M, N = pad_mat(p), pad_mat(q); i = k.lower()
        P.append(P_(f"{i}_lo_bracket", f"{n} lower bracket", "Fixes the lower end of the pump to the thrust cone.", TI, inst("lo_bracket", lower, M), e, ["cone"]))
        P += bolts(f"{i}_lo_bolt", f"{n} lower bracket bolt", "Holds the bracket on the pump.", [at(M, (x, y, 6)) for x, y in pad_holes(p)], p["dir"], 6, 15, e, [f"st_{i}_lo_bracket"[3:]], pull=34)
        P += bolts(f"{i}_lo_cross", f"{n} lower bracket cross bolt", "Joins the bracket to the fork of the thrust cone.", [at(M, (x, 14, 24)) for x in (-8, 8)], dirn(M, (0, 1, 0)), 6, 36, e * 0.6, ["cone"], pull=44)
        P.append(lock_wire(f"{i}_lo_wire", f"{n} lower bracket safety wire", at(M, (-8, 14, 24)), at(M, (8, 14, 24)), dirn(M, (0, 1, 0)), 6, e * .6, [f"{i}_lo_cross01"]))
        for j, x in enumerate((-8, 8)): P.append(P_(f"{i}_lo_nut{j+1}", f"{n} lower bracket cross nut {j+1}", "Holds the cross bolt.", BOLT, inst("nut6", lambda: nut(6), place_matrix(at(M, (x, -14, 24)), dirn(M, (0, 1, 0)), _rnd.uniform(0, 60))), e * 0.6 - dirn(M, (0, 1, 0)) * 30, ["cone", f"{i}_lo_cross{j+1:02d}"]))
        P.append(P_(f"{i}_up_fork", f"{n} upper fork", "Gives the two tie rods of the pump one common hinge.", TI, inst("up_fork", upper, N), e * 1.1, []))
        P += bolts(f"{i}_up_bolt", f"{n} upper fork bolt", "Holds the fork on the pump.", [at(N, (x, y, 6)) for x, y in pad_holes(q)], q["dir"], 6, 15, e * 1.1, [f"{i}_up_fork"], pull=30)
        for j in (1, 2):
            A, B, ax = RODS[f"{k}{j}"]; R = tie_rod(f"{i}_tie{j}", f"{n} tie rod {j}", "Steadies the top of the pump but lets it grow and shrink with temperature.", A, B, ax, e * 0.5, ("cone", f"{i}_up_fork")); R = [r for r in R if "_pin2" not in r.id]; P += R
        P += clevis_pin(f"{i}_tie_pin", f"{n} common hinge pin", _pumppin(k, q["pos"][2]), Z3, 4, 16, e * 0.9, [f"{i}_up_fork"], pull=30, spin=25)
    return P
def arm(name, foot_names, pad, legs, extra=None):
    """Printed forked arm: machined plates at both ends, smooth members between. legs = list of (points, radii)."""
    PM = pad_mat(pad); fs = [(pad_M(k), CPAD[k][3], CPAD[k][4]) for k in foot_names]; pts = np.vstack([l[0] for l in legs]); w2 = 26.0 if name != "tbv_arm" else 21.5; hz = pad["h"] / 2; FTK = 7.0
    def F(P):
        d = slab(P, PM @ place_matrix((0, 0, 3.2)), hz - 0.6, w2 - 0.6, 3.4, 2.5)
        for M, hh, hw in fs: d = smax(d, slab(P, M @ place_matrix((0, 0, FTK / 2 - .3)), hh - 0.6, hw - 0.6, FTK / 2 - .1, 2.5), 4)
        for C, R in legs: d = smax(d, chain(P, C, R), 8)
        return d if extra is None else extra(P, d)
    allp = np.vstack([pts, PM[:3, 3]] + [M[:3, 3] for M, _, _ in fs]); lo, hi = allp.min(0) - 32, allp.max(0) + 32; m = lev(F, (*lo, *hi), 2.8); m = thin(relax(m, F).simplify(0.03), 2600); sub = [T(PM, box(2 * hz + 56, 2 * w2 + 16, 24, 0, (20, 0, -12)))]
    sub += [T(PM, cyl(pad["bolt"] / 2 + 0.15, -1, 9).translate((x, y, 0))) for x, y in pad_holes(pad)] + [T(PM, cyl(pad["bolt"] * 1.12 + 0.4, 7, 26).translate((x, y, 0))) for x, y in pad_holes(pad)]
    k = MOVK.get(name); add = [T(PM, cham_prism(rect(2 * hz, 2 * w2, 4), 0, 7, 0.7, 0.7))] + [T(M, cham_prism(rect(2 * hh, 2 * hw, 3), 0, FTK, 0.7, 0.7)) for M, hh, hw in fs]
    if k: A, B, ax = RODS[k]; s, c = fork(B, ax, A - B, 12); add.append(s); sub.append(c)
    for (M, hh, hw), f in zip(fs, foot_names): sub += [T(M, box(2 * hh + 14, 2 * hw + 14, 20, 0, (0, 0, -10)))] + [T(M, cyl(3.15, -1, 9).translate((x, y, 0))) for x, y, _ in PADH[f]] + [T(M, cyl(7.0, FTK, 30).translate((x, y, 0))) for x, y, _ in PADH[f]]
    return one(cut(union([m] + add), sub)).simplify(0.05)
MOVK = {"mfv_arm": "MFV", "mov_arm": "MOV"}
def valve_arms():
    P = []
    for k, feet, e in (("MFV", ("mfv1", "mfv2"), (-70, -70, 10)), ("MOV", ("mov1", "mov2"), (70, -70, 10))):
        p = L.PADS[k]; M = pad_mat(p); i = k.lower(); n = PL[k]; legs = []; fm = [pad_M(f) for f in feet]
        for f, sy in zip(fm, (1, -1)):
            e1 = f[:3, 3]; sy = 1 if (e1 - p["pos"]) @ M[:3, 1] > 0 else -1; a, b = at(M, (0, sy * 20, 4)), at(f, (0, 0, 5)); m1, m2 = at(M, (0, sy * 19, 24)), at(f, (0, 0, 26)); C = spline([a, m1, (m1 + m2) / 2 + Z3 * (5 if k == "MFV" else -4), m2, b], 13); t = np.linspace(0, 1, 13); legs.append((C, 5.6 - 1.0 * np.sin(np.pi * t)))
        c1, c2 = legs[0][0][5], legs[1][0][5]; mid = (c1 + c2) / 2; legs.append((np.array([c1, mid - Z3 * 1.0, c2]), np.array([4.2, 3.4, 4.2])))
        if k == "MOV": c3, c4 = legs[0][0][9], legs[1][0][9]; legs.append((np.array([c1, (c1 + c4) / 2, c4]), np.array([3.6, 3.0, 3.6])))
        A, B, ax = RODS[k]; u = unit(A - B); legs.append((np.array([at(M, (10, -9, 5)), at(M, (17, 0, 6)), B - u * 8]), np.array([5, 6.5, 7.0]))); legs.append((np.array([at(M, (10, 9, 5)), at(M, (17, 0, 6))]), np.array([5, 6.5])))
        P.append(P_(f"{i}_arm", f"{n} support arm", "Forked arm that carries the valve from the thrust cone.", TI, cached(f"{i}_arm", lambda: arm(f"{i}_arm", feet, p, legs)), e, ["cone"]))
        P += bolts(f"{i}_pad_bolt", f"{n} arm bolt", "Holds the arm on the valve.", [at(M, (x, y, 7)) for x, y in pad_holes(p)], p["dir"], 5, 16, e, [f"{i}_arm"], pull=26)
        for q, f in enumerate(feet): P += bolts(f"{i}_foot{q+1}_bolt", f"{n} arm foot {q+1} bolt", "Holds the arm on the thrust cone.", [at(fm[q], (x, y, 7)) for x, y, _ in PADH[f]], fm[q][:3, 2], 6, 16.5, np.array(e) * .9, [f"{i}_arm"], pull=26)
        P += tie_rod(f"{i}_stay", f"{n} stay", "Slanted rod that carries the weight of the valve and sets its height.", A, B, ax, np.array(e) * 0.6 + [0, 0, 30], ("cone", f"{i}_arm"))
    p = L.PADS["TBV"]; M = pad_mat(p); f = pad_M("tbv"); e = np.array((40, 90, 10.0)); t0, t1 = at(f, (13, 0, 5)), at(f, (-13, 0, 5)); q0, q1 = at(M, (0, 16.5, 4)), at(M, (0, -16.5, 4)); c = (at(f, (0, 0, 34)) + at(M, (0, 0, 26))) / 2 + Z3 * 3
    legs = [(spline([t0, at(f, (11, 0, 22)), c], 7), np.linspace(5.6, 5.4, 7)), (spline([t1, at(f, (-11, 0, 22)), c], 7), np.linspace(5.6, 5.4, 7)), (spline([c, at(M, (3, 15, 22)), q0], 7), np.linspace(5.4, 5.0, 7)), (spline([c, at(M, (3, -15, 22)), q1], 7), np.linspace(5.4, 5.0, 7))]
    P.append(P_("tbv_arm", "Bypass valve support arm", "Branching arm that carries the bypass valve from the thrust cone.", TI, cached("tbv_arm", lambda: arm("tbv_arm", ("tbv",), p, legs)), e, ["cone"]))
    P += bolts("tbv_pad_bolt", "Bypass valve arm bolt", "Holds the arm on the bypass valve.", [at(M, (x, y, 7)) for x, y in pad_holes(p)], p["dir"], 5, 16, e, ["tbv_arm"], pull=26)
    P += bolts("tbv_foot_bolt", "Bypass valve arm foot bolt", "Holds the arm on the thrust cone.", [at(f, (x, y, 7)) for x, y, _ in PADH["tbv"]], f[:3, 2], 6, 16.5, e * .9, ["tbv_arm"], pull=26); return P
def act_brackets():
    P = []; dx = R_ACT_LO - 88.0; dz = Z_ACT_LO - 258.0
    def br():
        f = cham_prism(rect(38, 50, 4), 0, 6.5, 0.7, 0.7); o = soften(cadd([circ(dz, dx, 14), CrossSection.hull_points(np.array([(-18, 3), (18, 3), (dz + 13, dx - 4), (dz - 13, dx - 4)], float))]), 1.0)
        o = csub(o, [circ(dz, dx, 5), CrossSection.hull_points(np.array([(-10.5, 12), (9, 12), (-6.5, 28), (9.5, 28)], float)).offset(-2, JoinType.Miter).offset(2, JoinType.Round, 2, 24)]); c = cham_prism(o, 8, 12.2, 0.7, 0.7).rotate((90, 0, 0)); m = union([f, c, c.mirror((0, 1, 0)), box(30, 18, 5, 0, (0, 0, 8.4)), box(4, 18, 22, 0, (-11.8, 0, 17))])
        return cut(m, [cyl(3.15, -1, 9).translate((x, y, 0)) for x, y, _ in PADH["act1"]] + [cyl(3.4, -1, 14, n=40).translate((x, 0, 0)) for x in (-6, 6)] + [ycyl(5, -30, 30, dz, dx), ycyl(17, -8, 8, dz, dx)])
    for k, (az, side) in enumerate(((45, "Right"), (135, "Left"))):
        M = pad_M(f"act{k+1}"); e = radial(az) * 60; P.append(P_(f"act{k+1}_bracket", f"{side} actuator bracket", "Passes the push of the actuator into the thrust cone.", TI, inst("act_bracket", lambda: thin(br(), 1500), M), e, ["cone"]))
        P += bolts(f"act{k+1}_br_bolt", f"{side} actuator bracket bolt", "Holds the actuator bracket on the thrust cone.", [at(M, (x, y, 6.5)) for x, y, _ in PADH["act1"]], radial(az), 6, 16.5, e, [f"act{k+1}_bracket"], pull=26)
        for w in (0, 1): P.append(lock_wire(f"act{k+1}_wire{w+1}", f"{side} actuator bracket safety wire {w+1}", at(M, (-13, (-19, 19)[w], 6.5)), at(M, (13, (-19, 19)[w], 6.5)), radial(az), 6, e, [f"act{k+1}_br_bolt{1+w:02d}"]))
        lo, hi = act_ends(az); tn = dirn(M, (0, 1, 0))
        P += clevis_pin(f"act{k+1}_pin_lo", f"{side} actuator lower hinge pin", lo, tn, 5, 12.2, radial(az) * 70, [f"act{k+1}_bracket", f"act{k+1}_race_lo"], pull=30, spin=90); P += clevis_pin(f"act{k+1}_pin_up", f"{side} actuator upper hinge pin", hi, tn, 5, 14.5, radial(az) * 70 + Z3 * 60, ["frame", f"act{k+1}_race_up"], pull=30, spin=90)
    return P

# ================================================================== controller mount, shields, straps, small hardware
def controller_mount():
    P = []; M = pad_M("box"); p = L.PADS["BOX"]; N = pad_mat(p); e = np.array((0, 60, 0.0)); y0 = CPAD["box"][1]; iso = [(sx * 23, sy * 14) for sx in (-1, 1) for sy in (-1, 1)]; H = p["pos"][1] - 12 - (y0 + 5.0)
    def carrier():
        o = soften(cadd([rect(27, 40, 3)] + [bar((x * .35, y), (x, y), 13, 15) for x, y in iso]), 4); o = csub(o, [circ(0, 0, 6)] + [circ(x, y, 2.65, 24) for x, y, _ in PADH["box"]] + [circ(x, y, 2.65, 24) for x, y in iso]); return cham_prism(o, 0, 5, 0.6, 0.6)
    P.append(P_("box_carrier", "Controller mount cross", "Four-armed bracket on the cone that holds the shock mounts.", AL, T(M, thin(carrier(), 1300)), e * .5, ["cone"]))
    P += bolts("box_carrier_bolt", "Controller mount cross bolt", "Holds the cross on the thrust cone.", [at(M, (x, y, 5)) for x, y, _ in PADH["box"]], (0, 1, 0), 5, 14, e * .5, ["box_carrier"], pull=14)
    def cushion(): a = np.linspace(0, H, 19); return rev([(2.65, 0)] + [(6.6 + 1.3 * abs(math.sin(math.pi * z / H * 3)), z) for z in a] + [(2.65, H)], 28)
    def tray():
        o = rect(64, 74, 6); q = [(-19, 0, 14, 20), (19, 0, 14, 20)]; m = cham_prism(csub(o, [circ(x, y, 2.65, 24) for x, y in iso]), -12, 0, 0.8, 0.8)
        holes = pad_holes(p); t = [cyl(2.5, -13, 1).translate((x, y, 0)) for x, y in holes] + [cyl(5.2, -6.5, 1).translate((x, y, 0)) for x, y in iso]
        t.append(cham_prism(soften(csub(rect(34, 60, 4), [rect(3, 80), rect(80, 3)]), 0.01), -13, 1, 0, 0) ^ union([box(200, 200, 40)]) if True else None); pock = [cham_prism(rect(13.5, 9, 2, sx * 21.0, sy * 0), -13, 1, 0, 0) for sx in (-1, 1) for sy in (1,)]
        return cut(m, t[:-1] + [t[-1] - union([cyl(8.2, -20, 5).translate((x, y, 0)) for x, y in iso])] + pock)
    P.append(P_("box_tray", "Controller mounting plate", "Flat plate that the engine controller is bolted to.", AL, T(N, tray()), e * 1.2, ["box_cushion1"]))
    for i, (x, y) in enumerate(iso):
        s = _rnd.uniform(0, 90); P.append(P_(f"box_cushion{i+1}", f"Controller shock mount {i+1}", "Knitted steel cushion that keeps engine vibration out of the controller.", "Braided stainless sleeve", inst("cushion", cushion, M @ place_matrix((x, y, 5), (0, 0, 1))), e * .85, ["box_carrier"]))
    P += bolts("box_iso_bolt", "Controller shock mount bolt", "Ties plate, cushion and cross together.", [at(N, (x, y, -6.5)) for x, y in iso], (0, 1, 0), 5, round(5.5 + H + 5 + 5.5, 2), e * 1.2, ["box_tray"], head="socket", pull=26, wash=False)
    for i, (x, y) in enumerate(iso): P.append(P_(f"box_iso_nut{i+1}", f"Controller shock mount nut {i+1}", "Holds the shock mount bolt.", BOLT, inst("nut5", lambda: nut(5), place_matrix(at(M, (x, y, 0)), (0, 1, 0), 20 + 13 * i)), e * .3, ["box_carrier"]))
    return P
def shields():
    """Two small curved shields where the hot turbine ducts pass the wiring on the cone. Outside: foil, then fibre, then the formed sheet."""
    P = []; R0 = 95.0
    for k, (az, side, z0, z1, ha) in enumerate(((180, "Methane pump side", 208, 242, 19), (0, "Oxygen pump side", 206, 240, 17))):
        e = radial(az) * 45; n = 0
        def seg(r0, r1, za, zb, h): m = ring(r0, r1, za, zb); lim = prism([(0, 0), tuple(polar(200, az - h)[:2]), tuple(polar(200, az)[:2]), tuple(polar(200, az + h)[:2])], 100, 300); return m ^ lim
        pts = [(az + s * (ha - 4), (z0 + z1) / 2 + 3 * s) for s in (1, -1)]; hole = lambda r: [put(cyl(r, -20, 20), polar(R0, a, z), radial(a)) for a, z in pts]
        sh = seg(R0, R0 + .8, z0, z1, ha) + (seg(R0, R0 + 4.6, z0 - .8, z0, ha) + seg(R0, R0 + 4.6, z1, z1 + .8, ha)) + union([ring(R0 - 1.0, R0 + .4, z, z + 4) ^ prism([(0, 0), tuple(polar(200, az - ha + 7)[:2]), tuple(polar(200, az)[:2]), tuple(polar(200, az + ha - 7)[:2])], 100, 300) for z in (z0 + 7, z1 - 11)])
        P.append(P_(f"shield{k+1}_sheet", f"{side} heat shield", "Formed sheet that shades the wiring from the warm turbine duct.", SS, cut(sh, hole(2.2)), e, []))
        P.append(P_(f"shield{k+1}_felt", f"{side} heat shield filling", "Fibre layer that slows the heat.", "Ceramic fibre blanket", cut(seg(R0 + .8, R0 + 3.6, z0, z1, ha - .6), hole(5.2)), e * 1.4, [f"shield{k+1}_sheet"]))
        P.append(P_(f"shield{k+1}_foil", f"{side} heat shield foil", "Shiny face that throws heat back.", "Gold-coated polyimide foil", cut(seg(R0 + 3.6, R0 + 4.2, z0, z1, ha - .6), hole(5.2)), e * 1.8, [f"shield{k+1}_felt"]))
        for j, (a, z) in enumerate(pts):
            b = az + (1 if j == 0 else -1) * float(_legth(z)); foot = cq(b, z); tip = polar(R0, a, z); d = radial(a); so = union([put(ccyl(4, -5, 0, .4), tip, d), sweep(np.array([foot - unit(foot * [1, 1, 0]) * 1, tip - d * 4]), 3.2, 24)])
            P.append((f"shield{k+1}_leg{j+1}", f"{side} heat shield leg {j+1}", so, put(cyl(2, -5, 1), tip, d), e * .5)); P += bolts(f"shield{k+1}_bolt{j+1}", f"{side} heat shield bolt {j+1}", "Holds the shield on its leg.", [tip + d * .8], d, 4, 5.4, e * 2, [f"shield{k+1}_sheet"], pull=12)
    return P
def flat_strap(C, w, t): n = 4; return sweep(C, 1, section=[(-w / 2, -t / 2), (w / 2, -t / 2), (w / 2, t / 2), (-w / 2, t / 2)])
def ground_straps():
    P = []
    for i, (az, k, aup) in enumerate(((250, "gnd", 247.5), (70, "gnd2", 67.5))):
        M = pad_M(k); nm = f"Ground strap {i+1}"; e = radial(az) * 50 + Z3 * 25; a = at(M, (0, 0, 0)); b = polar(36, aup, FT); lugm = lambda: cham_prism(soften(cadd([circ(0, 0, 6), rect(16, 9, 1, 9, 0)]), 2), 0, 1.6, .3, .3) - cyl(2.65, -1, 3); bar_ = lambda: box(9, 9.6, 3.6, .7, (16, 0, 1.8))
        L1 = place_matrix(a, radial(az), up=-polar(1, az + 90)); up_ = unit(radial(aup) + polar((-.25, .2)[i], aup + 90)); L2 = place_matrix(b, Z3, up=up_)
        P.append(P_(f"strap{i+1}_lug1", f"{nm} lower lug", "Ring that bolts the strap to the thrust cone.", "Silver-plated nickel alloy", inst("strap_lug", lambda: lugm() + bar_(), L1), e * .6, ["cone"])); P.append(P_(f"strap{i+1}_lug2", f"{nm} upper lug", "Ring that bolts the strap to the frame.", "Silver-plated nickel alloy", inst("strap_lug", None, L2), e * 1.5, ["frame"]))
        s0, s1 = at(L1, (20.5, 0, 1.8)), at(L2, (20.5, 0, 1.8)); d0, d1 = dirn(L1, (1, 0, 0)), dirn(L2, (1, 0, 0)); mid = (s0 + s1) / 2; out = unit(mid * [1, 1, 0]); C = spline([s0, s0 + d0 * 8 + out * 3, mid + out * 22 - Z3 * 10, s1 + d1 * 16 + Z3 * 0.5, s1 + d1 * 6, s1], 40, d0, -d1)
        P.append(P_(f"strap{i+1}", nm, "Loose braid that carries stray electric current past the ball joint without holding it.", "Braided stainless sleeve", strap_body(C, 7.5, 2.4), e, [f"strap{i+1}_lug1", f"strap{i+1}_lug2"]))
        P += bolts(f"strap{i+1}_bolt1", f"{nm} lower bolt", "Holds the strap on the thrust cone.", [a + radial(az) * 1.6], radial(az), 5, 10, e * .6, [f"strap{i+1}_lug1"], pull=18); P += bolts(f"strap{i+1}_bolt2", f"{nm} upper bolt", "Holds the strap on the frame.", [b + Z3 * 1.6], Z3, 5, 12, e * 1.5, [f"strap{i+1}_lug2"], pull=18)
    return P
def strap_body(C, w, t):
    """Flat braid of round-cornered section with a woven ripple."""
    n = 16; a = np.arange(n) * 2 * np.pi / n; S = []
    for i in range(len(C)): q = 1 + 0.06 * np.cos(4 * a + i * np.pi); S.append(np.stack([w / 2 * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .6 * q, t / 2 * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .7 * q], 1))
    Tn, U, V = frames(C); z = np.cross(Tn, np.array([0, 0, 1.0])); X = C[:, None] + np.array(S)[..., :1] * V[:, None] + np.array(S)[..., 1:] * U[:, None]; return loft_pts(X)
def small_parts():
    P = []
    for i in range(len(STUDS)):
        M = stud_M(i); e = M[:3, 2] * 24
        P.append(P_(f"clip_stud{i+1:02d}", f"Clamp stud {i+1}", "Threaded stud where a cable or pipe clamp can be fixed.", BOLT, inst("cstud", lambda: rev([(0, -8), (1.7, -8), (2, -7.7), (2, 0), (2, 12.4), (1.6, 13), (0, 13)], 24), M), e, ["cone"]))
        P.append(P_(f"clip_nut{i+1:02d}", f"Clamp stud nut {i+1}", "Holds the clamp on its stud.", BOLT, inst("cnut", lambda: nut(4).rotate((180, 0, 0)), M @ place_matrix((0, 0, 0), (0, 0, 1), 17 * i)), e * 1.6, [f"clip_stud{i+1:02d}", "cone"]))
    for i, k in enumerate(("lift1", "lift2")):
        M = pad_M(k); mk = lambda: union([rev([(0, -12), (3.5, -12), (4, -11.5), (4, 0), (8, 0), (8.4, .4), (8.4, 3.2), (7, 4), (5, 7.5), (0, 7.5)], 40), sweep(np.array([[0, 11 * math.cos(t), 17 + 11 * math.sin(t)] for t in np.linspace(0, 2 * np.pi, 33)[:-1]]), 3.2, 12, closed=True)])
        P.append(P_(f"lift_eye{i+1}", f"Lifting eye {i+1}", "Eye bolt for hoisting the engine.", BOLT, inst("lifteye", mk, M), M[:3, 2] * 40, ["cone"]))
    return P
def clamps():
    P = []; bar_ = lambda: Manifold.hull(union([box(102, 24, 6.5, 1.0, (0, 0, 498.85)), cyl(30, 495.6, 502.1)])).rotate((0, 0, 90)); zt = (494.0, 504.0)
    def half():
        o = rect(2 * CLX, 126, 9); o = cham_prism(o, *zt, .8, .8); o = o - bar_() - cyl(37, 480, 495.6) - (cyl(30, 495, 510)) - box(25, 14, 12, 0, (0, 48, 490)) - box(25, 14, 12, 0, (0, -48, 490)) - box(23.6, 102.4, 30, 0, (0, 0, 498)); o = o - box(200, 200, 60, 0, (-99.85 - .0, 0, 500)) + Manifold()
        w = [cham_prism(rounded_poly([(29, s * 26), (33.5, s * 22), (33.5, s * 50), (20, s * 50)], 2), 490, 510, 0, 0) for s in (1, -1)]; return cut(o, w + [cyl(2.65, -5, 60).rotate((0, 90, 0)).translate((0, s * 57, 499)) for s in (1, -1)])
    h = half(); inner = h - union([cyl(2.5, 10, 60).rotate((0, 90, 0)).translate((0, y, CLAMP_Z)) for y in (-21, 21)]); 
    for s, nm, i in ((1, "Methane", "f"), (-1, "Oxygen", "o")):                              # local +X points to the engine axis
        M = place_matrix((-166 * s, 0, 0), Z3, up=(s, 0, 0)); O = M @ rot4(180); e = np.array((-s * 40, 0, 90.0))
        P.append(P_(f"saddle_{i}_in", f"{nm} inlet line saddle, inner half", "Ties the tank end of the inlet line to the frame.", AL, inst("saddle_in", lambda: inner, M), e, ["frame"])); P.append(P_(f"saddle_{i}_out", f"{nm} inlet line saddle, outer half", "Closes the saddle round the inlet line.", AL, inst("saddle_out", lambda: h, O), e * [2.4, 1, 1], []))
        P += bolts(f"saddle_{i}_bolt", f"{nm} inlet line saddle bolt", "Draws the two halves of the saddle together.", [at(O, (CLX, y, 499)) for y in (-57, 57)], dirn(O, (1, 0, 0)), 5, 2 * CLX + 6, e * [3, 1, 1], [f"saddle_{i}_out"], pull=22)
        for j, y in enumerate((-57, 57)): P.append(P_(f"saddle_{i}_nut{j+1}", f"{nm} inlet line saddle nut {j+1}", "Holds the saddle bolt.", BOLT, inst("nut5", lambda: nut(5), place_matrix(at(M, (CLX, y, 499)), -dirn(M, (1, 0, 0)), 11 * j + 7)), e, [f"saddle_{i}_in"]))
        P += bolts(f"saddle_{i}_fix", f"{nm} saddle fixing bolt", "Holds the saddle on the frame.", [at(M, (CLX + 9, y, CLAMP_Z)) for y in (-21, 21)], dirn(M, (1, 0, 0)), 5, 16, e * .6, ["frame"], pull=26)
    return P
def rounded_poly(p, r): c = cs(p); c = c if c.area() > 0 else cs(p[::-1]); return c.offset(-r, JoinType.Miter).offset(r, JoinType.Round, 2, 24)

def build():
    _rnd.seed(R1); P = []; c = cached("cone", cone); sh = shields(); legs = [q for q in sh if isinstance(q, tuple)]; sh = [q for q in sh if not isinstance(q, tuple)]
    c = one(union([c] + [q[2] for q in legs]) - union([q[3] for q in legs] + [solid_of(q) for q in sh if q.id.endswith("_sheet")]))
    P.append(P_("cone", "Thrust cone", "Printed titanium frame that carries the push of the ring chamber up to the ball joint.", TI, c, (0, 0, 26), ["foot_bolt01w"]))
    P += bolts("foot_bolt", "Thrust cone foot bolt", "Holds the thrust cone on the injector.", [polar(86, 7.5 + 15 * k, 160) for k in range(24)], Z3, 5, 18, (0, 0, 26), ["cone"], pull=22)
    g, tb = gimbal(); P += g; P.append(P_("frame", "Gimbal frame", "Open titanium frame that passes the engine's push to the vehicle and holds the actuators.", TI, frame(tb), (0, 0, 150), ["gimbal_socket"]))
    P += bolts("frame_bolt", "Gimbal frame bolt", "Holds the frame on the gimbal socket.", [p + [0, 0, 494.6] for p in tb], Z3, 6, 20, (0, 0, 150), ["frame"], pull=30)
    for i, (a, r) in enumerate(VEH): z = 487.0; p = polar(r, a, z); P += bolts(f"veh_bolt{i+1}", f"Vehicle bolt {i+1}", "Holds the frame on the vehicle.", [p], -Z3, 8, 24, (0, 0, 150), ["frame"], pull=26)
    P += actuator(1, "Right", 45) + actuator(2, "Left", 135) + act_brackets() + pump_brackets() + valve_arms() + controller_mount() + sh + ground_straps() + small_parts() + clamps(); return P
