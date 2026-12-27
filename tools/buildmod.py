"""python tools/buildmod.py <module> [...]  -> builds src/<module>.py and stores its parts in out/_cache/<module>.pkl (arrays, not code objects).
Everything else (checks, GLB, renders) reads that store, so one module can be rebuilt while the others stay as they are."""
import sys, time, pickle, importlib, os, numpy as np
from common import *
import common
def mesh_np(m): q = m.to_mesh(); return np.asarray(q.vert_properties)[:, :3].astype(np.float32), np.asarray(q.tri_verts).astype(np.int32)
def build(mod):
    t = time.time(); common.PROTO.clear(); ps = importlib.import_module(mod).build(); out, protos, bad = [], {}, []
    for p in ps:
        s = solid_of(p); n = len(s.decompose()) if not s.is_empty() else 0
        if n != 1 or s.volume() < 0.01: bad.append(f"{p.id}: {n} bodies, volume {s.volume():.3f}")
        if p.group not in GROUPS: bad.append(f"{p.id}: unknown group {p.group}")
        if p.material not in MATERIALS: bad.append(f"{p.id}: unknown material {p.material}")
        v, f = mesh_np(s); r = dict(id=p.id, name=p.name, group=p.group, function=p.function, material=p.material, explode=[float(x) for x in p.explode], touches=list(p.touches), notes=p.notes, kind=kind_of(p.id, p.kind), module=mod,
                                    v=v, f=f, volume=s.volume(), bbox=[float(x) for x in s.bounding_box()], heat=None if p.heat is None else np.clip(p.heat(v), 0, 1).astype(np.float32), inst=None)
        if isinstance(p.solid, Inst):
            k = f"{mod}:{p.solid.key}"; r["inst"] = (k, p.solid.M)
            if k not in protos: protos[k] = mesh_np(PROTO[p.solid.key])
        out.append(r)
    ids = [p["id"] for p in out]; bad += [f"duplicate id {i}" for i in {i for i in ids if ids.count(i) > 1}]; nm = [p["name"] for p in out]; bad += [f"duplicate name {i}" for i in {i for i in nm if nm.count(i) > 1}]
    os.makedirs(f"{ROOT}/out/_cache", exist_ok=True); tmp = f"{ROOT}/out/_cache/{mod}.tmp"; pickle.dump(dict(module=mod, parts=out, protos=protos, bad=bad, seconds=time.time() - t), open(tmp, "wb")); os.replace(tmp, f"{ROOT}/out/_cache/{mod}.pkl")
    tri = sum(len(p["f"]) for p in out); u = sum(len(p["f"]) for p in out if p["inst"] is None) + sum(len(f) for _, f in protos.values())
    print(f"[{mod}] {len(out)} parts, {tri} triangles ({u} stored), {time.time()-t:.1f}s"); [print("  BAD", b) for b in bad]; return bad
def load(mods=None):
    import glob
    P, Q = [], {}
    for f in sorted(glob.glob(f"{ROOT}/out/_cache/*.pkl")):
        if os.path.basename(f).startswith("tmp") or (mods and os.path.basename(f)[:-4] not in mods): continue
        d = pickle.load(open(f, "rb")); P += d["parts"]; Q.update(d["protos"])
    return P, Q
def to_solid(p): return Manifold(Mesh(p["v"], p["f"].astype(np.uint32)))
if __name__ == "__main__": sys.exit(1 if sum([build(m) for m in sys.argv[1:]], []) else 0)
