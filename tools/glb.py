"""Writes the web model. One NAMED node per part (identity transform, so a viewer can move it freely), holding one unnamed child that carries the mesh.
Repeated parts share one mesh. Positions 16 bit, normals 8 bit (KHR_mesh_quantization). Heat tint goes into vertex colours. Units metres, Y up."""
import json, struct, numpy as np
from common import MATERIALS, Manifold, Mesh
RAMP = np.array([.0, .12, .30, .46, .58, .70, .82, 1.0]); RCOL = np.array([(1, 1, 1), (1, 1, 1), (.98, .82, .52), (.82, .52, .28), (.52, .27, .36), (.27, .28, .56), (.35, .48, .62), (.36, .33, .32)])
RCOP = np.array([(1, 1, 1), (.98, .96, .95), (.86, .74, .66), (.66, .50, .46), (.50, .36, .42), (.40, .36, .47), (.36, .37, .40), (.24, .22, .22)])
def light(v, f, tol, dev=0.2):
    """Web copy of a part: drop triangles that change the shape by less than tol mm, then thin out big meshes as far as the measured
    deviation (400 sample points of the original against the copy) stays under dev mm. The checks and pictures use the full solid, never this copy."""
    if tol <= 0: return v, f
    m = Manifold(Mesh(v.astype(np.float32), f.astype(np.uint32))).simplify(tol); q = m.to_mesh(); v, f = np.asarray(q.vert_properties)[:, :3].astype(np.float32).copy(), np.asarray(q.tri_verts).astype(np.int32).copy()
    if len(f) < 500 or dev <= 0: return v, f.astype(int)
    import fast_simplification as fs, trimesh
    rng = np.random.default_rng(0); t = v[f]; A = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); i = rng.choice(len(f), 400, p=A / A.sum()); r = rng.random((400, 2)); fl = r.sum(1) > 1; r[fl] = 1 - r[fl]
    S = np.vstack([t[i, 0] + r[:, :1] * (t[i, 1] - t[i, 0]) + r[:, 1:] * (t[i, 2] - t[i, 0]), v[rng.choice(len(v), min(400, len(v)), replace=False)]])
    for red in (.65, .5, .35, .2):
        try: w, g = fs.simplify(v, f, target_reduction=red, agg=5); g = g[(g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2])]; d = trimesh.proximity.closest_point(trimesh.Trimesh(w, g, process=False), S)[1]
        except Exception: continue
        if d.max() < dev * 2 and np.quantile(d, .98) < dev: return w.astype(np.float32), g.astype(int)
    return v, f.astype(int)
def corners(v, f, deg=28.0):
    """Split vertices only where the surface turns by more than deg. Returns (positions, normals, faces, source vertex)."""
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); ar = np.linalg.norm(fn, axis=1); un = fn / np.maximum(ar, 1e-12)[:, None]
    cv = f.ravel(); cf = np.repeat(np.arange(len(f)), 3); o = np.argsort(cv, kind="stable"); s = np.searchsorted(cv[o], np.arange(len(v) + 1)); deg_ = np.diff(s); C = np.cos(np.radians(deg)); N = np.zeros((len(cv), 3)); n_each = deg_[cv]
    pos = 0; order = np.arange(len(cv)); cum = np.cumsum(n_each)
    while pos < len(cv):                                           # all (corner, neighbouring face) pairs, a few million at a time
        end = max(pos + 1, int(np.searchsorted(cum, (cum[pos - 1] if pos else 0) + 4_000_000))); I = order[pos:end]; pos = end; k = np.repeat(I, n_each[I]); off = np.arange(len(k)) - np.repeat(np.cumsum(n_each[I]) - n_each[I], n_each[I]); g = cf[o[s[cv[k]] + off]]
        m = np.einsum("ij,ij->i", un[cf[k]], un[g]) > C; [np.add.at(N[:, a], k[m], fn[g[m], a]) for a in range(3)]
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); q = np.round(N * 127).astype(np.int8); key = np.c_[cv, q.astype(int)]; u, idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return v[u[:, 0]], q[idx], inv.reshape(-1, 3), u[:, 0]
def write(path, parts, protos, tol=0.02):
    buf, views, acc, meshes, nodes, mats, mi, mk = bytearray(), [], [], [], [], [], {}, {}; tri = 0
    def add(a, target, ct, typ, norm=False, stride=None, mm=None):
        while len(buf) % 4: buf.append(0)
        views.append(dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes, target=target) | (dict(byteStride=stride) if stride else {})); buf.extend(a.tobytes())
        acc.append(dict(bufferView=len(views) - 1, componentType=ct, count=len(a), type=typ) | (dict(normalized=True) if norm else {}) | (dict(min=mm[0], max=mm[1]) if mm else {})); return len(acc) - 1
    def material(m, tint):
        if (m, tint) not in mi:
            d, c, me, ro = MATERIALS[m]; mi[m, tint] = len(mats); mats.append(dict(name=m + (" (heat tinted)" if tint else ""), pbrMetallicRoughness=dict(baseColorFactor=[round((x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4), 4) for x in c] + [1.], metallicFactor=me, roughnessFactor=ro)))
        return mi[m, tint]
    def geometry(key, v, f, heat, mat):
        nonlocal tri
        tint = heat is not None and heat.max() > .12
        if (key, mat, tint) in mk: return mk[key, mat, tint]
        v0 = v; v, f = light(v, f, tol)
        if tint: from scipy.spatial import cKDTree; h0 = heat[cKDTree(v0).query(v)[1]]
        p, n, t, src = corners(v.astype(float), f); tri += len(t); c = (p.max(0) + p.min(0)) / 2; s = float((p.max(0) - p.min(0)).max() / 2) or 1.0; q = np.zeros((len(p), 4), np.int16); q[:, :3] = np.round((p - c) / s * 32767); nn = np.zeros((len(p), 4), np.int8); nn[:, :3] = n
        at = dict(POSITION=add(q, 34962, 5122, "VEC3", True, 8, (q[:, :3].min(0).tolist(), q[:, :3].max(0).tolist())), NORMAL=add(nn, 34962, 5120, "VEC3", True, 4))
        if tint: h = h0[src]; col = np.full((len(p), 4), 255, np.uint8); col[:, :3] = np.round(255 * np.stack([np.interp(h, RAMP, (RCOP if mat.startswith('Copper alloy') else RCOL)[:, k]) for k in range(3)], 1)); at["COLOR_0"] = add(col, 34962, 5121, "VEC4", True, 4)
        small = len(p) < 65535; ix = add(t.astype("<u2" if small else "<u4").ravel(), 34963, 5123 if small else 5125, "SCALAR"); meshes.append(dict(primitives=[dict(attributes=at, indices=ix, material=material(mat, tint))])); mk[key, mat, tint] = (len(meshes) - 1, c, s); return mk[key, mat, tint]
    R = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1.]]) @ np.diag([.001, .001, .001, 1])
    root = []
    for p in parts:
        M = np.eye(4)
        if p["inst"] is not None and (p["heat"] is None or p["heat"].max() <= .12): k, m = p["inst"]; M[:3, :4] = m; g, c, s = geometry(k, *protos[k], None, p["material"])
        else: g, c, s = geometry(p["id"], p["v"], p["f"], p["heat"], p["material"])
        D = np.diag([s, s, s, 1.]); D[:3, 3] = c; X = R @ M @ D; nodes.append(dict(mesh=g, matrix=[float(x) for x in X.T.ravel()])); nodes.append(dict(name=p["id"], children=[len(nodes) - 1], extras=dict(name=p["name"], group=p["group"], material=p["material"]))); root.append(len(nodes) - 1)
    while len(buf) % 4: buf.append(0)
    g = dict(asset=dict(version="2.0", generator="tools/glb.py", extras=dict(note="Display concept. Never built, never fired.")), extensionsUsed=["KHR_mesh_quantization"], extensionsRequired=["KHR_mesh_quantization"], scene=0, scenes=[dict(nodes=root)], nodes=nodes, meshes=meshes, materials=mats, accessors=acc, bufferViews=views, buffers=[dict(byteLength=len(buf))])
    j = json.dumps(g, separators=(",", ":")).encode(); j += b" " * (-len(j) % 4)
    with open(path, "wb") as fh: fh.write(struct.pack("<III", 0x46546C67, 2, 28 + len(j) + len(buf)) + struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(buf), 0x004E4942) + bytes(buf))
    return dict(megabytes=round((28 + len(j) + len(buf)) / 1e6, 2), stored_triangles=tri, named_nodes=len(root))
