"""Flood test: does each fluid really have an open path through the solid metal, and does it stay inside it?
Vertical lines are cast through every part on a STEP mm grid. Along each line the metal intervals are exact; what is left is empty space.
Empty stretches in neighbouring lines join when they overlap by more than MIN_OPEN mm. Connected empty space is one "region".
A stretch only counts where a STEP x STEP square of four neighbouring lines is empty together, so hairline gaps between faceted meshes of
touching cylinders do not read as leaks.
Then: every port a fluid passes must be in the same region as its tank inlet, and the regions of LOX, methane, hot gas and outside air
must differ until the points where the design mixes them. Openings wider than about 2 x STEP (0.7 mm) are always seen, narrower than STEP
(0.35 mm) never: running clearances and seal leakage are therefore NOT tested. This is a connection test, not a leak-tightness test.
The combustion chamber and gas generator are closed with virtual plugs at their injector faces and the open nozzle ends, because there the
fluids are meant to meet."""
import numpy as np, sys, json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, breadth_first_order
STEP = 0.35; MIN_OPEN = 0.35


def crossings(v, f, x0, y0, nx, ny):
    """All (column, z) where vertical grid lines cross the triangles of one mesh."""
    T = v[f]; a, b, c = T[:, 0], T[:, 1], T[:, 2]
    D = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    lo = np.ceil((T[:, :, :2].min(1) - [x0, y0]) / STEP).astype(int); hi = np.floor((T[:, :, :2].max(1) - [x0, y0]) / STEP).astype(int)
    lo = np.maximum(lo, 0); hi = np.minimum(hi, [nx - 1, ny - 1]); n = np.maximum(hi - lo + 1, 0); cnt = n[:, 0] * n[:, 1]; cnt[np.abs(D) < 1e-12] = 0
    col, zz = [], []; idx = np.where(cnt > 0)[0]; cum = np.cumsum(cnt[idx]); start = 0
    while start < len(idx):
        end = max(start + 1, np.searchsorted(cum, (cum[start - 1] if start else 0) + 4_000_000)); I = idx[start:end]; start = end
        k = np.repeat(I, cnt[I]); off = np.arange(len(k)) - np.repeat(np.cumsum(cnt[I]) - cnt[I], cnt[I])
        ix = lo[k, 0] + off // n[k, 1]; iy = lo[k, 1] + off % n[k, 1]; px = x0 + ix * STEP; py = y0 + iy * STEP
        w1 = ((px - a[k, 0]) * (c[k, 1] - a[k, 1]) - (c[k, 0] - a[k, 0]) * (py - a[k, 1])) / D[k]
        w2 = ((b[k, 0] - a[k, 0]) * (py - a[k, 1]) - (px - a[k, 0]) * (b[k, 1] - a[k, 1])) / D[k]
        m = (w1 >= 0) & (w2 >= 0) & (w1 + w2 <= 1); k = k[m]
        col.append(ix[m] * ny + iy[m]); zz.append(a[k, 2] + w1[m] * (b[k, 2] - a[k, 2]) + w2[m] * (c[k, 2] - a[k, 2]))
    return (np.concatenate(col), np.concatenate(zz)) if col else (np.zeros(0, int), np.zeros(0))


def box_mesh(lo, hi):
    import trimesh
    m = trimesh.creation.box(bounds=[lo, hi]); return np.array(m.vertices), np.array(m.faces)


def run(meshes, probes, order, plugs, label, lines=None):
    """meshes {id:(v,f)}; probes {name:(x,y,z)}; order {fluid:[probe names, inlet first]}; plugs [(lo,hi)] extra solid boxes."""
    items = list(meshes.items()) + [(f"plug{i}", box_mesh(*p)) for i, p in enumerate(plugs)]
    lo = np.min([v.min(0) for _, (v, f) in items], 0) - 4; hi = np.max([v.max(0) for _, (v, f) in items], 0) + 4
    x0, y0 = lo[0] + 0.01234, lo[1] + 0.02345; nx, ny = int((hi[0] - x0) / STEP) + 1, int((hi[1] - y0) / STEP) + 1
    C, A, B, odd = [], [], [], {}
    for pid, (v, f) in items:
        c, z = crossings(v, f, x0, y0, nx, ny)
        if not len(c): continue
        o = np.lexsort((z, c)); c, z = c[o], z[o]
        u, st, ct = np.unique(c, return_index=True, return_counts=True); bad = ct % 2 == 1
        if bad.any():                                        # a line grazed an edge; drop the last crossing of that line and count it
            odd[pid] = int(bad.sum()); keep = np.ones(len(c), bool); keep[(st + ct - 1)[bad]] = False; c, z = c[keep], z[keep]
        C.append(c[::2]); A.append(z[::2]); B.append(z[1::2])
    C, A, B = map(np.concatenate, (C, A, B))
    C = np.concatenate([C, C - 1, C - ny, C - ny - 1]); A = np.tile(A, 4); B = np.tile(B, 4); k = C >= 0; C, A, B = C[k], A[k], B[k]   # metal in any of the 4 lines blocks the square
    o = np.lexsort((A, C)); C, A, B = C[o], A[o], B[o]
    ncol = nx * ny; first = np.searchsorted(C, np.arange(ncol + 1))
    # empty stretches = gaps between the running top of the metal and the next interval, per line
    off = C * 1e4; top = np.maximum.accumulate(B + off) - off      # columns are far apart in this shifted scale, so the running top resets
    prev = np.empty(len(C)); prev[1:] = top[:-1]; isfirst = np.r_[True, C[1:] != C[:-1]]; prev[isfirst] = lo[2]
    g = A - prev > 0.03; islast = np.r_[C[1:] != C[:-1], True]; empty = np.setdiff1d(np.arange(ncol), C)
    vc = np.concatenate([C[g], C[islast], empty]); va = np.concatenate([prev[g], top[islast], np.full(len(empty), lo[2])])
    vb = np.concatenate([A[g], np.full(islast.sum(), hi[2]), np.full(len(empty), hi[2])])
    o = np.lexsort((va, vc)); vc, va, vb = vc[o], va[o], vb[o]; n = len(vc); fs = np.searchsorted(vc, np.arange(ncol + 1))
    E1, E2 = [], []
    for step, ok in ((ny, vc // ny < nx - 1), (1, vc % ny < ny - 1)):
        i = np.where(ok)[0]; nb = vc[i] + step; j = fs[nb]; e = fs[nb + 1]; k = 0
        while len(i):
            m = j < e; i, j, e = i[m], j[m], e[m]
            if not len(i): break
            m = np.minimum(vb[i], vb[j]) - np.maximum(va[i], va[j]) > MIN_OPEN; E1.append(i[m]); E2.append(j[m])
            j = j + 1
    E1, E2 = np.concatenate(E1), np.concatenate(E2); G = coo_matrix((np.ones(len(E1), np.int8), (E1, E2)), shape=(n, n)).tocsr()
    nreg, lab = connected_components(G, directed=False)

    def locate(p):
        best = None
        for dx in (0, 1, -1, 2, -2):
            for dy in (0, 1, -1, 2, -2):
                c = (int(round((p[0] - x0) / STEP)) + dx) * ny + int(round((p[1] - y0) / STEP)) + dy
                for r in range(fs[c], fs[c + 1]):
                    if va[r] + 0.05 < p[2] < vb[r] - 0.05 and (best is None or abs(dx) + abs(dy) < best[0]): best = (abs(dx) + abs(dy), r)
        return None if best is None else best[1]
    node = {k: locate(p) for k, p in probes.items()}; reg = {k: None if r is None else int(lab[r]) for k, r in node.items()}
    vol = lambda r: float(((vb - va) * (lab == r)).sum() * STEP * STEP / 1000)
    outside = int(lab[fs[0]]); G = G + G.T
    def xyz(r): return [round(float(x0 + (vc[r] // ny) * STEP), 1), round(float(y0 + (vc[r] % ny) * STEP), 1), round(float((va[r] + vb[r]) / 2), 1)]
    def path(a, b, cap=14):
        """A shortest open route between two stretches: shows WHERE a leak is."""
        _, pre = breadth_first_order(G, a, directed=False); q = [b]
        while q[-1] != a and pre[q[-1]] >= 0: q.append(pre[q[-1]])
        q = q[::-1]
        # where it gets out: the last point before the route first sees open sky above or below, and the parts nearest to it
        k = max(0, next((i for i, r in enumerate(q) if vb[r] >= hi[2] - 1e-6 or va[r] <= lo[2] + 1e-6), len(q)) - 1)
        pt = np.array(xyz(q[k])); near = sorted((float(np.linalg.norm(np.maximum(0, np.maximum(v.min(0) - pt, pt - v.max(0))))), float(np.linalg.norm(v - pt, axis=1).min()), i) for i, (v, f) in meshes.items())
        return dict(exit_point=xyz(q[k]), next_points=[xyz(r) for r in q[k + 1:k + 4]], parts_near_exit=[n[2] for n in sorted(near, key=lambda n: n[1])[:4]], start_of_route=[xyz(r) for r in q[:k + 1:max(1, (k + 1) // cap)]])
    out = dict(label=label, step_mm=STEP, regions=int(nreg), odd_lines=odd, probes={k: dict(at=[round(float(c), 1) for c in probes[k]], region=reg[k]) for k in probes}, fluids={}, passed=True)
    inlet = {fl: seq[0] for fl, seq in order.items()}
    for fl, seq in order.items():
        r0 = reg[seq[0]]; cut = [k for k in seq if reg[k] is None or reg[k] != r0]; leak = None
        if r0 is not None and r0 == outside: leak = path(node[seq[0]], fs[0])
        mixed = {o: path(node[seq[0]], node[k]) for o, k in inlet.items() if o != fl and r0 is not None and reg[k] == r0 and leak is None}
        ok = r0 is not None and not cut and leak is None and not mixed; out["passed"] &= ok
        out["fluids"][fl] = dict(from_=seq[0], reaches=[k for k in seq if k not in cut], not_reached=cut, opens_to_outside=leak, joined_with=mixed, volume_cm3=None if r0 is None else round(vol(r0), 1), passed=ok)
    # declared flow lines: every sample must lie in the flooded region of its own fluid
    out["flow_lines"] = {}
    for fl, segs in (lines or {}).items():
        r0 = reg[inlet[fl]] if fl in inlet else None; rep = []
        for s in segs:
            if s.get("open"): rep.append(dict(name=s["name"], module=s.get("module"), ok=True, not_tested="runs in the open nozzle, not in a passage")); continue
            P = np.array(s["pts"], float); sm = [P[0]]
            for a, b in zip(P[:-1], P[1:]):
                k = max(1, int(np.ceil(np.linalg.norm(b - a) / 1.5))); sm += [a + (b - a) * i / k for i in range(1, k + 1)]
            bad = [np.round(q, 1).tolist() for q in sm if (lambda n: n is None or int(lab[n]) != r0)(locate(q))]
            rep.append(dict(name=s["name"], module=s.get("module"), samples=len(sm), outside_own_fluid=len(bad), at=bad[:4], ok=len(bad) <= 0.02 * len(sm)))
        out["flow_lines"][fl] = dict(segments=rep, passed=bool(rep) and all(x["ok"] for x in rep))
    return out


def engine(meshes, element, gg_face_x=324.0, lines=None):
    """The engine's own probe points and plugs, taken from layout.py."""
    import layout as L
    P = {k: np.array(p["pos"]) - 3.0 * np.array(p["dir"]) for k, p in L.PORTS.items()}      # 3 mm inside each owner's bore
    order = {"lox": ["LOX_TANK", "LOX_PUMP_IN", "LOX_PUMP_OUT", "V_LOX_IN", "V_LOX_OUT", "LOX_DOME_IN", "LOX at injector face", "V_GGLOX_IN", "V_GGLOX_OUT", "GG_LOX_IN"],
             "fuel": ["FUEL_TANK", "FUEL_PUMP_IN", "FUEL_PUMP_OUT", "V_FUEL_IN", "V_FUEL_OUT", "F_MAN_IN", "Mid cooling channel", "F_COL_OUT", "F_PLEN_IN", "Methane at injector face",
                      "V_GGFUEL_IN", "V_GGFUEL_OUT", "GG_FUEL_IN"],
             "gg": ["GG_OUT", "TURB_GAS_IN", "TURB_EXH_OUT"]}
    zf = L.Z_FACE; a = np.radians(0)
    P["Mid cooling channel"] = np.array([L.r_inner(100.0) + L.T_HOT + L.CH_DEPTH / 2, 0.0, 100.0])
    # one injector element: the post bore on its axis, the methane ring 4.6 mm off that axis; both 3 mm up from the hot face
    ex, ey = element                                         # (x, y) of the injector element whose passages are declared in FLOW
    P["LOX at injector face"] = np.array([ex, ey, zf + 3]); u = np.array([ex, ey]) / np.hypot(ex, ey)
    P["Methane at injector face"] = np.array([*(np.array([ex, ey]) + 4.5 * u), zf + 3])
    plugs = [((-L.RC - 1, -L.RC - 1, zf - 2.0), (L.RC + 1, L.RC + 1, zf + 0.3)),            # main injector face
             ((L.TP_X - 32, -34, -218), (L.TP_X + 32, 34, -214.2)),   # exhaust exit
             (tuple(P["LOX_TANK"] + [-27, -27, 3.2]), tuple(P["LOX_TANK"] + [27, 27, 6])), (tuple(P["FUEL_TANK"] + [-25, 3.2, -25]), tuple(P["FUEL_TANK"] + [25, 6, 25]))]
    plugs.append(((gg_face_x - 0.6, -21, L.GG_AXIS[1] - 21), (gg_face_x + 0.3, 21, L.GG_AXIS[1] + 21)))      # gas generator face
    if getattr(L, "EXHAUST_FILM", False):                    # the exhaust now ends in the main nozzle: close the slot mouths with a cone that fills the nozzle there
        plugs = [q for q in plugs if not (len(q[0]) == 3 and q[0][2] == -218)]; z = np.linspace(-150.0, -88.0, 32); n = 256; a = np.arange(n) * 2 * np.pi / n
        r = np.array([L.r_inner(t) for t in z]) + 0.1; v = np.concatenate([np.stack([q * np.cos(a), q * np.sin(a), np.full(n, t)], 1) for q, t in zip(r, z)] + [[[0, 0, z[0]], [0, 0, z[-1]]]])
        k = np.arange(n); k1 = (k + 1) % n; f = []
        for i in range(len(z) - 1): b = i * n; f += [np.stack([b + k, b + k1, b + n + k1], 1), np.stack([b + k, b + n + k1, b + n + k], 1)]
        t = (len(z) - 1) * n; f += [np.stack([np.full(n, len(v) - 2), k1, k], 1), np.stack([np.full(n, len(v) - 1), t + k, t + k1], 1)]
        meshes = dict(meshes, _nozzle_plug=(v, np.concatenate(f))); order["gg"].append("EXH_RING_IN")
    return run(meshes, P, order, plugs, "engine", lines)


def load(root):
    import glob, os
    M = {}
    for f in glob.glob(f"{root}/*/*.npz"): z = np.load(f); M[os.path.basename(f)[:-4]] = (z["v"], z["f"])
    return M


def element_from_flow(flow):
    q = [g for g in flow["lox"] if g.get("module", "injector") == "injector"][-1]["pts"][-1]; return float(q[0]), float(q[1])


if __name__ == "__main__":
    # python tools/floodcheck.py  -> flood the last built parts in out/_cache (no CAD kernel, no queue slot, about 15 s)
    import glob, os, time
    from common import ROOT
    t = time.time(); flow = {}
    for f in glob.glob(f"{ROOT}/out/_cache/*/meta.json"):
        m = json.load(open(f))
        for k, s in m["flow"].items(): flow.setdefault(k, []).extend(dict(q, module=m["module"]) for q in s)
    r = engine(load(f"{ROOT}/out/_cache"), element_from_flow(flow), lines=flow)
    for k, f in r["fluids"].items():
        print(f"{k}: {'PASS' if f['passed'] else 'FAIL'}  volume {f['volume_cm3']} cm3  not reached {f['not_reached']}")
        if f["opens_to_outside"]: print("   opens to outside:", {x: f["opens_to_outside"][x] for x in ("exit_point", "next_points", "parts_near_exit")})
        for o, p in f["joined_with"].items(): print("   joined with", o, {x: p[x] for x in ("exit_point", "parts_near_exit", "start_of_route")})
    for k, f in r["flow_lines"].items():
        for g in f["segments"]:
            if not g["ok"]: print(f"   flow line leaves its fluid: {k} / {g['name']} ({g['module']}): {g['outside_own_fluid']} of {g['samples']} at {g['at'][:3]}")
    print(f"{time.time() - t:.0f}s")
