"""Shared contract and solid-modelling helpers. Units: millimetres. Engine axis = +Z (vehicle side up, exhaust down).
Every subsystem file src/<name>.py exposes  build() -> list[Part].  Every part is ONE closed solid (manifold3d.Manifold).
Kernel: manifold3d. Booleans are fast and the result is always watertight. Curves are facets, so CONCENTRIC PARTS THAT SHARE A RADIUS
MUST USE THE SAME SEGMENT COUNT: always take it from nseg(r) (the helpers do) and never rotate one of the two."""
import json, os, socket, datetime, math
from dataclasses import dataclass, field
import numpy as np
from manifold3d import Manifold, CrossSection, Mesh, CircularQuality, JoinType, OpType

ROOT = os.path.expanduser("~/engine")
SANDBOX = 'local'
def _version():
    try: return open(f"{ROOT}/run/VERSION").read().strip()
    except Exception: return "v0"
def log_event(agent, part, action, result, version=None, **extra):
    """Append one JSON line to run/events.jsonl. Only things that really happened, failures included."""
    rec = dict(t=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), sandbox=SANDBOX, agent=agent, part=part,
               version=version or _version(), action=action, result=result); rec.update(extra)
    with open(f"{ROOT}/run/events.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")

def kind_of(id, kind=""):
    import re
    return kind or re.sub(r"\d+", "#", id)
def log_decision(agent, question, options, choice, reason, evidence, parts, changed_mind="", time=None, rebuilt_from=""):
    """One line per REAL design decision in out/decisions.jsonl. options: list of what was really on the table. evidence: a check, picture, number or
    source that exists (say which). parts: ids or kinds. changed_mind: what later made you change it, or "". rebuilt_from: for decisions made
    earlier, the record you rebuilt them from (file, event, transcript); then give time as it stands in that record. Never invent."""
    rec = dict(t=time or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), agent=agent, question=question, options=options, choice=choice, reason=reason, evidence=evidence, parts=parts, changed_mind=changed_mind, version=_version())
    if rebuilt_from: rec["rebuilt_from"] = rebuilt_from
    os.makedirs(f"{ROOT}/out", exist_ok=True)
    with open(f"{ROOT}/out/decisions.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")

GROUPS = ["Ring chamber", "Plug nozzle", "Injector", "Methane turbopump", "Oxygen turbopump", "Valves", "Feed lines and joints",
          "Structure and gimbal", "Sensors and wiring"]
# material name -> (density kg/m3, sRGB base colour, metallic, roughness). The renderer adds surface texture by the same names.
MATERIALS = {
 "Copper alloy (GRCop-42)": (8790, (0.70, 0.42, 0.31), 1.0, 0.38), "Nickel alloy 718, machined": (8190, (0.50, 0.485, 0.46), 1.0, 0.27),
 "Nickel alloy 625, printed": (8440, (0.36, 0.345, 0.325), 1.0, 0.55), "Stainless steel 321, tube": (7920, (0.52, 0.51, 0.49), 1.0, 0.29),
 "Stainless steel 304L": (7930, (0.55, 0.55, 0.54), 1.0, 0.32), "Cobalt alloy 188": (8980, (0.30, 0.285, 0.28), 1.0, 0.42),
 "Titanium 6Al-4V": (4430, (0.34, 0.33, 0.335), 1.0, 0.44), "Aluminium 7075, clear anodised": (2810, (0.66, 0.68, 0.71), 1.0, 0.38),
 "Aluminium 6061, black anodised": (2700, (0.035, 0.036, 0.04), 0.6, 0.42), "Aluminium casting A357": (2680, (0.56, 0.57, 0.575), 1.0, 0.60),
 "Nickel-copper alloy K-500": (8440, (0.56, 0.505, 0.425), 1.0, 0.27), "Alloy steel A286, bolts": (7920, (0.31, 0.30, 0.29), 1.0, 0.36),
 "Silver-plated nickel alloy": (8300, (0.86, 0.85, 0.82), 1.0, 0.18), "Silicon nitride ceramic": (3200, (0.10, 0.10, 0.11), 0.0, 0.18),
 "Bearing steel 440C": (7650, (0.70, 0.70, 0.71), 1.0, 0.10), "Carbon graphite": (1850, (0.06, 0.06, 0.065), 0.0, 0.50),
 "Glass-filled PTFE": (2200, (0.90, 0.89, 0.85), 0.0, 0.45), "Gold-coated polyimide foil": (1420, (0.80, 0.55, 0.25), 1.0, 0.28),
 "Ceramic fibre blanket": (200, (0.80, 0.78, 0.73), 0.0, 0.92), "Braided stainless sleeve": (4000, (0.46, 0.46, 0.45), 1.0, 0.45),
 "Wire loom sleeve, black": (1400, (0.03, 0.03, 0.033), 0.0, 0.70), "Wire insulation, orange": (1600, (0.85, 0.30, 0.05), 0.0, 0.45),
 "Wire insulation, white": (1600, (0.88, 0.88, 0.86), 0.0, 0.45), "Wire insulation, blue": (1600, (0.05, 0.18, 0.55), 0.0, 0.45),
 "Copper wire": (8960, (0.90, 0.50, 0.32), 1.0, 0.30), "Epoxy circuit board": (1850, (0.03, 0.22, 0.10), 0.0, 0.35), "Magnet steel": (7500, (0.45, 0.45, 0.47), 1.0, 0.35),
}

@dataclass
class Part:
    id: str               # unique snake_case id with your module prefix, e.g. "ch_outer_liner"
    name: str             # plain unique name for visitors, no jargon, no abbreviations, e.g. "Outer cooled wall"
    group: str            # one of GROUPS
    function: str         # ONE plain sentence: what it does
    material: str         # a key of MATERIALS
    solid: object         # Manifold, or an Inst (see inst()) for repeated parts so the file stays small
    explode: tuple = (0, 0, 0)       # exploded-view offset in mm
    touches: list = field(default_factory=list)  # ids it MUST touch (measured by the check). List the ones that matter.
    heat: object = None   # optional f(points Nx3)->0..1, heat tint: 0 bare, 0.3 straw, 0.55 bronze/purple, 0.8 blue, 1 grey-burnt
    notes: str = ""
    kind: str = ""        # repeated parts share one explanation; default: the id with its numbers replaced by #

PROTO = {}                # shared shapes for repeated parts
class Inst:
    def __init__(s, key, M): s.key, s.M = key, np.asarray(M, float)[:3, :4]
    @property
    def solid(s): return PROTO[s.key].transform(s.M)
def inst(key, make, M):
    """Repeated part: make() builds the shape once at the origin; M (4x4 from place_matrix) puts it in position."""
    if key not in PROTO: PROTO[key] = make()
    return Inst(key, M)
def solid_of(p): return p.solid.solid if isinstance(p.solid, Inst) else p.solid

# ------------------------------------------------------------------ basic solids
def nseg(r):
    """Facets around a circle. Concentric parts with the same radius get the same count, so faces mate exactly."""
    return 240 if r > 60 else 144 if r > 32 else 96 if r > 16 else 64 if r > 8 else 40 if r > 3.2 else 24 if r > 1.2 else 14
def rev(poly, n=None, deg=360.0):
    """Revolve closed (r,z) polygon(s) round Z. poly: list of points, or list of loops. n fixed by the LARGEST radius unless given;
    if a small bore must mate with another part built separately, cut it with cyl()/ring() so both use nseg(bore)."""
    loops = [poly] if np.ndim(poly[0][0]) == 0 else poly
    c = CrossSection.even_odd([np.asarray(l, float) for l in loops]); r = max(np.max(np.asarray(l, float)[:, 0]) for l in loops)
    return Manifold.revolve(c, int(n or nseg(r)), deg)
def cyl(r, z0, z1, r2=None, n=None): return Manifold.cylinder(z1 - z0, r, r if r2 is None else r2, int(n or nseg(max(r, r2 or 0)))).translate((0, 0, z0))
def ring(ri, ro, z0, z1): return cyl(ro, z0, z1) - cyl(ri, z0 - 1, z1 + 1)
def ccyl(r, z0, z1, c=0.4):
    """Cylinder with chamfered ends."""
    return rev([(0, z0), (r - c, z0), (r, z0 + c), (r, z1 - c), (r - c, z1), (0, z1)], nseg(r))
def box(dx, dy, dz, c=0.0, centre=(0, 0, 0)):
    """Box centred at centre; c = chamfer on all edges (use 0.5-2 mm, sharp boxes look fake)."""
    if c <= 0: m = Manifold.cube((dx, dy, dz), True)
    else:
        P = [(sx * (dx / 2 - (0 if k == 0 else c)), sy * (dy / 2 - (0 if k == 1 else c)), sz * (dz / 2 - (0 if k == 2 else c)))
             for k in range(3) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
        m = Manifold.hull_points(np.array(P, float))
    return m.translate(tuple(map(float, centre)))
def prism(pts, z0, z1, c=0.0):
    """Extrude a 2D outline (x,y) from z0 to z1."""
    return CrossSection.non_zero([np.asarray(pts, float)]).extrude(z1 - z0).translate((0, 0, z0))
def rounded(pts, r):
    """Round the corners of a 2D outline."""
    c = CrossSection.non_zero([np.asarray(pts, float)])
    return c.offset(-r, JoinType.Round, 2.0, 32).offset(2 * r, JoinType.Round, 2.0, 32).offset(-r, JoinType.Round, 2.0, 32)
def union(ms):
    ms = [m for m in ms if m is not None and not m.is_empty()]; return Manifold.batch_boolean(ms, OpType.Add) if len(ms) > 1 else ms[0]
def cut(m, tools):
    return Manifold.batch_boolean([m] + [t for t in tools if not t.is_empty()], OpType.Subtract)
def one(m):
    """Keep the largest body; raises if what is thrown away is more than 2 percent, because that means the design is broken."""
    d = m.decompose()
    if len(d) == 1: return m
    d.sort(key=lambda q: -q.volume()); lost = sum(q.volume() for q in d[1:])
    if lost > 0.02 * d[0].volume(): raise ValueError(f"solid falls into {len(d)} pieces, {lost:.1f} of {m.volume():.1f} mm3 loose")
    return d[0]

# ------------------------------------------------------------------ placing things
def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def place_matrix(pos, dir=(0, 0, 1), spin=0.0, up=None):
    """4x4 that takes the local Z axis to dir and the origin to pos; spin in degrees about dir. up fixes where local X points."""
    z = unit(dir); h = np.asarray(up, float) if up is not None else (np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0]))
    x = unit(h - z * (h @ z)); y = np.cross(z, x); a = math.radians(spin); M = np.eye(4)
    M[:3, 0] = x * math.cos(a) + y * math.sin(a); M[:3, 1] = np.cross(z, M[:3, 0]); M[:3, 2] = z; M[:3, 3] = pos; return M
def put(m, pos, dir=(0, 0, 1), spin=0.0, up=None): return m.transform(place_matrix(pos, dir, spin, up)[:3])
def polar(r, deg, z=0.0): a = math.radians(deg); return np.array([r * math.cos(a), r * math.sin(a), z])
def radial(deg): return polar(1.0, deg)
def rotz(m, deg): return m.rotate((0, 0, float(deg)))
def around(m, n, start=0.0, step=None): return [rotz(m, start + k * (step or 360.0 / n)) for k in range(n)]

# ------------------------------------------------------------------ tubes
def path(points, bend, step_deg=7.5):
    """Polyline through points with every corner replaced by an arc of radius bend (one number or one per corner). Returns Nx3."""
    P = [np.asarray(p, float) for p in points]; out = [P[0]]; nb = len(P) - 2; B = [bend] * nb if np.ndim(bend) == 0 else list(bend)
    for i in range(1, len(P) - 1):
        a, b = unit(P[i - 1] - P[i]), unit(P[i + 1] - P[i]); th = math.acos(np.clip(a @ b, -1, 1)); turn = math.pi - th
        if turn < 1e-3: out.append(P[i]); continue
        t = B[i - 1] / math.tan(th / 2); lim = [np.linalg.norm(P[i - 1] - P[i]), np.linalg.norm(P[i + 1] - P[i])]
        if t > min(lim) + 1e-6: raise ValueError(f"bend radius {B[i-1]} does not fit at corner {i}: needs {t:.1f} mm of straight, has {min(lim):.1f}")
        c = P[i] + unit(a + b) * B[i - 1] / math.sin(th / 2); s, e = P[i] + a * t - c, P[i] + b * t - c; n = max(2, int(math.degrees(turn) / step_deg) + 1)
        for k in range(n + 1):
            f = k / n; out.append(c + (math.sin((1 - f) * turn) * s + math.sin(f * turn) * e) / math.sin(turn))
    out.append(P[-1]); q = [out[0]]
    for p in out[1:]:
        if np.linalg.norm(p - q[-1]) > 1e-3: q.append(p)
    return np.array(q)
def spline(points, n=60, t0=None, t1=None):
    """Smooth curve through points (Nx3). t0/t1: optional end directions, so a tube leaves a port square to it."""
    from scipy.interpolate import CubicSpline
    P = np.asarray(points, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    bc = ("natural" if t0 is None else (1, unit(t0)), "natural" if t1 is None else (1, unit(t1)))
    bc = tuple((2, np.zeros(3)) if b == "natural" else b for b in bc); return CubicSpline(d, P, bc_type=bc)(np.linspace(0, d[-1], n))
def frames(C, closed=False):
    """Twist-free frames along a curve."""
    T = np.gradient(C, axis=0) if not closed else np.roll(C, -1, 0) - np.roll(C, 1, 0)
    if not closed: T[0], T[-1] = C[1] - C[0], C[-1] - C[-2]
    T /= np.linalg.norm(T, axis=1, keepdims=True); h = np.array([0, 0, 1.0]) if abs(T[0][2]) < 0.9 else np.array([1.0, 0, 0])
    U = [unit(h - T[0] * (h @ T[0]))]
    for i in range(1, len(C)):
        u = U[-1] - T[i] * (U[-1] @ T[i]); U.append(unit(u))
    U = np.array(U); return T, U, np.cross(T, U)
def sweep(C, r, n=None, closed=False, extend=(0, 0), section=None):
    """Solid round bar along curve C. r: number or one radius per point (tapered scroll). section: optional Kx2 outline (x along U,y along V)
    instead of a circle. extend lengthens the two ends (use for bores). Bend radius must exceed r."""
    C = np.array(C, float)
    if not closed:
        if extend[0]: C[0] = C[0] - unit(C[1] - C[0]) * extend[0]
        if extend[1]: C[-1] = C[-1] + unit(C[-1] - C[-2]) * extend[1]
    T, U, V = frames(C, closed); m = len(C); R = np.broadcast_to(np.asarray(r, float), (m,))
    if section is None: n = int(n or nseg(R.max())); a = np.arange(n) * 2 * np.pi / n; S = np.stack([np.cos(a), np.sin(a)], 1)[None] * R[:, None, None]
    else: S = np.broadcast_to(np.asarray(section, float), (m,) + np.shape(section)[-2:]); n = S.shape[1]
    X = C[:, None] + S[..., :1] * U[:, None] + S[..., 1:] * V[:, None]
    if closed:       # shift the last ring's start so the seam closes without a twist
        i = np.argmin(np.linalg.norm(X[-1] + (C[0] - C[-1]) - X[0][0], axis=1)) if section is None else 0; sh = i
    v = X.reshape(-1, 3); k = np.arange(n); k1 = (k + 1) % n; F = []
    for i in range(m if closed else m - 1):
        a, b = i * n, ((i + 1) % m) * n
        if closed and i == m - 1: p, p1 = (k + sh) % n, (k1 + sh) % n; F += [np.stack([a + p, a + p1, b + k1], 1), np.stack([a + p, b + k1, b + k], 1)]
        else: F += [np.stack([a + k, a + k1, b + k1], 1), np.stack([a + k, b + k1, b + k], 1)]
    if not closed:
        v = np.vstack([v, C[:1], C[-1:]]); c0, c1 = len(v) - 2, len(v) - 1; e = (m - 1) * n
        F += [np.stack([np.full(n, c0), k1, k], 1), np.stack([np.full(n, c1), e + k, e + k1], 1)]
        if section is not None:   # non-convex outlines: cap by triangulating properly
            import mapbox_earcut as ec
            t = ec.triangulate_float64(np.array(S[0], float, order="C"), np.array([n], np.uint32)).reshape(-1, 3).astype(int); q = S[0][t]
            if np.sum((q[:, 1, 0] - q[:, 0, 0]) * (q[:, 2, 1] - q[:, 0, 1]) - (q[:, 2, 0] - q[:, 0, 0]) * (q[:, 1, 1] - q[:, 0, 1])) < 0: t = t[:, ::-1]
            v = v[:-2]; F = F[:-2] + [t[:, ::-1], t + e]
    M = Manifold(Mesh(np.asarray(v, np.float32), np.concatenate(F).astype(np.uint32)))
    if str(M.status()) != "No error": raise ValueError(f"sweep failed: {M.status()}")
    return M if M.volume() > 0 else Manifold(Mesh(np.asarray(v, np.float32), np.concatenate(F).astype(np.uint32)[:, ::-1]))
def tube(C, ro, ri): return sweep(C, ro) - sweep(C, ri, extend=(1, 1), n=nseg(np.max(ro)))
def torus(R, r, z=0.0, ri=0.0, n=None):
    """Ring tube round the axis; ri>0 makes it hollow."""
    k = nseg(r) if r > 3.2 else 24; a = np.arange(k) * 2 * np.pi / k; f = lambda q: [(R + q * math.cos(t), z + q * math.sin(t)) for t in a]
    return rev([f(r)] + ([f(ri)] if ri > 0 else []), n)
def scroll(R, z, r_big, r_small, start_deg, n=144, sweep_deg=340.0):
    """Curve and radii of a tapered manifold round the axis: widest at start_deg, narrowing the way real manifolds do as flow leaves.
    Returns (curve, radii) for sweep()/tube(). Inner side of the tube stays on one radius."""
    a = np.linspace(0, sweep_deg, n); f = np.sqrt(np.linspace(1, (r_small / r_big) ** 2, n)); r = r_big * f; RR = R - r_big + r
    t = np.radians(start_deg + a); return np.stack([RR * np.cos(t), RR * np.sin(t), np.full(n, z)], 1), r

# ------------------------------------------------------------------ joints, fasteners, small hardware (all at the origin, pointing +Z)
def bolt(d, grip, head="hex", wire=False):
    """Bolt: head sits on z=0 and rises, shank goes DOWN to -grip. Heads: hex (flanged), twelve (twelve-point flanged, the usual engine bolt), socket."""
    h = d * (0.9 if head != "socket" else 1.0); fl = ccyl(d * 0.98, 0, d * 0.22, d * 0.06)
    if head == "hex": a = np.radians(np.arange(6) * 60); R = d * 0.88; b = prism(np.c_[R * np.cos(a), R * np.sin(a)], d * 0.1, h) ^ rev([(0, 0), (d * 0.95, 0), (d * 0.95, h - d * 0.12), (d * 0.74, h), (0, h)], 40)
    elif head == "twelve":
        a = np.radians(np.arange(24) * 15); R = np.where(np.arange(24) % 2 == 0, d * 0.80, d * 0.70)
        b = (prism(np.c_[R * np.cos(a), R * np.sin(a)], d * 0.1, h) ^ rev([(0, 0), (d * 0.9, 0), (d * 0.9, h - d * 0.1), (d * 0.68, h), (0, h)], 40)) - cyl(d * 0.32, h - d * 0.25, h + 1)
    else: b = ccyl(d * 0.80, 0, h, d * 0.08); a = np.radians(np.arange(6) * 60); fl = b - prism(np.c_[d * 0.46 * np.cos(a), d * 0.46 * np.sin(a)], h - d * 0.55, h + 1); b = None
    s = rev([(0, -grip), (d / 2 - d * 0.1, -grip), (d / 2, -grip + d * 0.1), (d / 2, 0.02), (0, 0.02)], nseg(d / 2))
    m = union([fl, s] + ([b] if b else []))
    if wire: m = m - cyl(d * 0.1, -d, d, n=10).rotate((90, 0, 0)).translate((0, 0, h * 0.62))
    return m
def nut(d):
    """Flanged nut whose bearing face is z=0 and whose body goes DOWN (sits on the far side of the joint). Bore = d."""
    a = np.radians(np.arange(6) * 60); h = d * 0.95
    m = (prism(np.c_[d * 0.88 * np.cos(a), d * 0.88 * np.sin(a)], -h, 0) ^ rev([(0, -h), (d * 0.74, -h), (d * 0.95, -h + d * 0.12), (d * 0.95, 0), (0, 0)], 40)) + ccyl(d, -d * 0.2, 0, d * 0.05)
    return m - cyl(d / 2, -h - 1, 1)
def flange_size(bore):
    """One flange family for the whole engine, so both sides of a joint always agree. bore = inside diameter."""
    d = 4.0 if bore <= 16 else 5.0 if bore <= 26 else 6.0; wall = 1.6 if bore <= 16 else 2.0 if bore <= 26 else 2.4
    od_tube = bore + 2 * wall; pcd = od_tube + 2 * d * 1.25 + 1.0; od = pcd + 2.3 * d; n = max(6, int(round(math.pi * pcd / (d * 3.4) / 2)) * 2)
    return dict(bolt=d, wall=wall, od_tube=od_tube, pcd=pcd, od=od, n=n, t=max(4.5, d * 1.15), seal_r=bore / 2 + wall * 0.5 + 1.9)
def flange(bore, weld_neck=6.0, seal_groove=False, scallop=True):
    """Pipe flange: mating face on z=0, body rises to z=t, then a neck of the pipe's own size up to z=t+weld_neck. Scalloped rim between bolts.
    The side with seal_groove=True holds the metal seal ring. Bolt i sits at angle 360*(i+0.5)/n from local X."""
    s = flange_size(bore); t = s["t"]; ro = s["od_tube"] / 2; o = s["od"] / 2
    m = rev([(0, 0), (o - 0.4, 0), (o, 0.4), (o, t - 0.6), (o - 0.6, t), (ro + 2.0, t), (ro + 0.6, t + 0.6), (ro, t + 2.0), (ro, t + weld_neck), (0, t + weld_neck)], nseg(ro))
    k = []
    for i in range(s["n"]):
        a = 360 * (i + 0.5) / s["n"]; p = polar(s["pcd"] / 2, a); k.append(cyl(s["bolt"] / 2 + 0.15, -1, t + 1, n=20).translate(tuple(p)))
        if scallop: w = math.pi * s["od"] / s["n"] - 2.5 * s["bolt"]; k.append(cyl(max(w, 1) * 0.62, -1, t + 1, n=32).translate(tuple(polar(o + max(w, 1) * 0.30, a + 180 / s["n"]))))
    m = cut(m, k + [cyl(bore / 2, -1, t + weld_neck + 1)])
    if seal_groove: r = s["seal_r"]; m = m - ring(r - 1.0, r + 1.0, -1, 1.2)
    return m
def seal_ring(bore):
    r = flange_size(bore)["seal_r"]; return ring(r - 1.0, r + 1.0, 0, 1.2)
def weld_bead(r, w=None, n=None):
    """Weld bead round a pipe of outside radius r, centred on z=0, with the ripple of a real orbital weld. Sits ON the pipe: bore = r."""
    w = w or max(1.3, min(3.0, r * 0.16)); h = w * 0.34; k = int(n or nseg(r)); m = rev([(r, -w / 2), (r + h * 0.75, -w * 0.28), (r + h, 0), (r + h * 0.75, w * 0.28), (r, w / 2)], k)
    def f(p):
        a = np.arctan2(p[:, 1], p[:, 0]); q = np.hypot(p[:, 0], p[:, 1]); out = q > r + 1e-3; d = np.where(out, h * 0.05 * np.cos(np.round(a / (2 * np.pi) * k) * np.pi), 0); s = (q + d) / q
        return np.c_[p[:, 0] * s, p[:, 1] * s, p[:, 2]]
    return m.warp_batch(f)
def bellows(ri, conv, pitch, height, t=0.6):
    """Bellows from z=0 to z=conv*pitch: rounded folds, inside radius ri, wall t, folds stand out by height."""
    n = conv * 10 + 1; z = np.linspace(0, conv * pitch, n); w = 0.5 - 0.5 * np.cos(z / pitch * 2 * np.pi); w = w ** 0.7; r = ri + w * height
    d = np.gradient(r, z); q = np.sqrt(1 + d ** 2); ro = [(a + t / u, b - t * c / u) for a, b, c, u in zip(r, z, d, q)]; ro[0] = (r[0] + t, z[0]); ro[-1] = (r[-1] + t, z[-1])
    return rev([(a, b) for a, b in zip(r, z)] + ro[::-1], nseg(ri))
def tube_fitting(od):
    """Small screwed tube connection seen everywhere on engines: hexagon nut + collar. Tube of outside diameter od passes through; z from 0 to 2.4*od."""
    a = np.radians(np.arange(6) * 60); R = od * 1.02; L = od * 1.5
    m = (prism(np.c_[R * np.cos(a), R * np.sin(a)], 0, L) ^ rev([(0, 0), (R * 0.9, 0), (R * 1.02, od * 0.14), (R * 1.02, L - od * 0.14), (R * 0.9, L), (0, L)], 40)) + rev([(0, L - 0.1), (od * 0.78, L - 0.1), (od * 0.78, od * 1.9), (od * 0.62, od * 2.4), (0, od * 2.4)], 40)
    return m - cyl(od / 2, -1, od * 3)
def p_clip(od, w=None, foot=None, hole=3.2):
    """Loop clamp holding a tube of outside diameter od whose axis is local Z, foot pointing along +X with a bolt hole along Y."""
    w = w or max(5.0, od * 0.8); t = 0.9; r = od / 2; foot = foot or 9.0
    m = cyl(r + t, -w / 2, w / 2, n=nseg(r)) + box(r + foot, 2 * t, w, 0, ((r + foot) / 2, 0, 0))
    m = m - cyl(r, -w, w); return m - cyl(hole / 2, -5, 5, n=20).rotate((90, 0, 0)).translate((r + foot - w * 0.5, 0, 0))
def loft_pts(sections):
    """Solid through a stack of equal-length closed 3D outlines (list of Kx3), planar convex ends: blades, vanes, volutes, legs."""
    S = np.asarray(sections, float); m, n = S.shape[:2]; v = S.reshape(-1, 3); k = np.arange(n); k1 = (k + 1) % n; F = []
    for i in range(m - 1): a, b = i * n, (i + 1) * n; F += [np.stack([a + k, a + k1, b + k1], 1), np.stack([a + k, b + k1, b + k], 1)]
    v = np.vstack([v, S[0].mean(0), S[-1].mean(0)]); e = (m - 1) * n; F += [np.stack([np.full(n, len(v) - 2), k1, k], 1), np.stack([np.full(n, len(v) - 1), e + k, e + k1], 1)]
    F = np.concatenate(F).astype(np.uint32); M = Manifold(Mesh(v.astype(np.float32), F))
    if str(M.status()) != "No error": raise ValueError(f"loft failed: {M.status()}")
    return M if M.volume() > 0 else Manifold(Mesh(v.astype(np.float32), F[:, ::-1]))

# ------------------------------------------------------------------ heat tint
def heat_z(z_hot, z_cold, power=1.0, peak=1.0): return lambda p: peak * np.clip((p[:, 2] - z_cold) / (z_hot - z_cold), 0, 1) ** power
def heat_near(points, radius, peak=0.8):
    """Tint around welds or hot joints: peak at the points, fading to nothing at radius."""
    Q = np.atleast_2d(np.asarray(points, float))
    def f(p):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(Q).query(p); return peak * np.clip(1 - d / radius, 0, 1)
    return f
def heat_ends(C, radius, peak=0.7): return heat_near([C[0], C[-1]], radius, peak)

# ------------------------------------------------------------------ a complete bolted joint at a port
def port_flange(port, seal_groove=False, neck=6.0, outward=False):
    """The flange at a layout port. outward=False: the OWNER's half (body goes back into the owner). outward=True: the pipe's half."""
    d = np.asarray(port["dir"], float); d = d if outward else -d
    m = flange(port["bore"], neck, seal_groove); up = port.get("up"); return m.transform(_port_matrix(port, outward)[:3])
def _port_matrix(port, outward):
    """Both halves share local X, so the bolt holes line up."""
    d = unit(port["dir"]); h = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0]); M = place_matrix(port["pos"], d, 0, h)
    if not outward: M = M @ np.diag([1.0, -1.0, -1.0, 1.0])
    return M
def port_joint(prefix, plain, port, group="Feed lines and joints", explode=(0, 0, 0), neck=6.0, owner=None, head="twelve"):
    """PIPE-SIDE half of a joint: flange (with seal groove), silver seal ring, bolts and nuts. Returns list[Part]; the pipe itself is yours and
    starts at pos + dir*(t+neck). The owner's half must be port_flange(port) so that the holes line up. owner: id of the owner's part."""
    s = flange_size(port["bore"]); M = _port_matrix(port, True); t = s["t"]; d = s["bolt"]; fid = f"{prefix}_flange"; e = np.asarray(explode, float); own = [owner] if owner else []
    P = [Part(fid, f"{plain} flange", group, "Bolts the pipe to its neighbour so the joint can be opened again.", "Nickel alloy 718, machined", port_flange(port, True, neck, True), tuple(e), own),
         Part(f"{prefix}_seal", f"{plain} seal ring", group, "Soft-plated metal ring, squeezed in its groove so nothing leaks from the joint.", "Silver-plated nickel alloy", inst(f"seal{port['bore']}", lambda: seal_ring(port["bore"]), M), tuple(e * 0.8), [fid])]
    for i in range(s["n"]):
        q = polar(s["pcd"] / 2, 360 * (i + 0.5) / s["n"]); B = M @ place_matrix(q + [0, 0, t], (0, 0, 1), 0); N = M @ place_matrix(q + [0, 0, -t], (0, 0, 1), 0); u = unit(port["dir"])
        P.append(Part(f"{prefix}_bolt{i+1:02d}", f"{plain} bolt {i+1}", group, "Clamps the two flange faces together.", "Alloy steel A286, bolts", inst(f"bolt{d}_{t}_{head}", lambda: bolt(d, 2 * t + d * 1.15, head), B), tuple(e + u * 26), [fid]))
        P.append(Part(f"{prefix}_nut{i+1:02d}", f"{plain} nut {i+1}", group, "Holds the bolt on the far side of the joint.", "Alloy steel A286, bolts", inst(f"nut{d}", lambda: nut(d), N), tuple(e * 0.5 - u * 14), own + [f"{prefix}_bolt{i+1:02d}"]))
    return P

# ------------------------------------------------------------------ sensor bosses: the owner builds them, harness.py screws a sensor in
def boss_add(pos, dir, h=6.0, root=3.0): return put(union([ccyl(6.5, -root, h, 0.5), cyl(8.0, -root, h * 0.35)]), pos, dir)
def boss_cut(pos, dir, h=6.0, through=0.0):
    """8 mm threaded hole 5 mm deep, then (through > 0) a 2 mm passage going on through mm below the surface point into the fluid."""
    t = [cyl(4.0, h - 5, h + 1)] + ([cyl(1.0, -through, h)] if through else []); return put(union(t), pos, dir)
