"""Pictures of the engine or any part of it, by Blender Cycles.
python tools/look.py OUT.png [--mods chamber,plug] [--only id_prefix,id_prefix] [--hide id_prefix,...] [--az 295 --el 15] [--at x,y,z --size MM]
     [--cut half:270 | wedge:225:315 | z:120 | none] [--keep id_prefix,...(parts left whole)] [--explode 1.0] [--res 1100x1300] [--spp 32] [--lens 85] [--final]
az: where the camera stands (270 = front, 0 = +X side). size: height in mm that fills the picture; without --at/--size the picture fits what is shown.
cut half:A removes everything on the side facing azimuth A (plane through the axis); wedge:A:B removes that pie slice; z:H removes all above H."""
import sys, os, json, pickle, subprocess, time, argparse, math, tempfile, numpy as np
import buildmod
from common import MATERIALS, ROOT, Manifold, prism, box
def cutter(spec):
    k, *a = spec.split(":"); a = [float(x) for x in a]; R = 3000.0
    if k == "z": return Manifold.cube((2 * R, 2 * R, R)).translate((-R, -R, a[0])), [((0, 0, 1), a[0])]
    if k == "half": a = [a[0] - 90, a[0] + 90]
    lo, hi = a; hi += 360 if hi < lo else 0; t = np.radians(np.linspace(lo, hi, 9)); pts = np.vstack([[0, 0], np.c_[np.cos(t), np.sin(t)] * R]) if hi - lo != 180 else np.c_[np.cos(t), np.sin(t)] * R
    pl = [((-math.sin(math.radians(x)), math.cos(math.radians(x)), 0), 0.0) for x in (lo, hi)]; return prism(pts, -R, R), pl
def scene(o):
    P, Q = buildmod.load(o.mods.split(",") if o.mods else None)
    if o.only: P = [p for p in P if p["id"].startswith(tuple(o.only.split(",")))]
    if o.hide: P = [p for p in P if not p["id"].startswith(tuple(o.hide.split(",")))]
    keep = tuple(o.keep.split(",")) if o.keep else ("\0",); C, planes = cutter(o.cut) if o.cut and o.cut != "none" else (None, []); items, meshes = [], {}
    for p in P:
        T = np.eye(4); T[:3, 3] = np.array(p["explode"]) * o.explode; k = p["id"]; heat = p["heat"]; v, f = p["v"], p["f"]; cutf = None; M = np.eye(4)
        if C is not None and not p["id"].startswith(keep):
            b = p["bbox"]; s = buildmod.to_solid(p); r = s - C
            if r.is_empty(): continue
            if abs(r.volume() - s.volume()) > 1e-6 * s.volume():
                v0 = v; v, f = buildmod.mesh_np(r); c = v[f]; cutf = np.zeros(len(f), bool)
                for n, d in planes: cutf |= np.all(np.abs(c @ np.array(n, float) - d) < 2e-3, 1)
                if heat is not None:
                    from scipy.spatial import cKDTree
                    heat = heat[cKDTree(v0).query(v)[1]]
                meshes[k] = (v, f, heat, cutf); items.append((p["id"], k, T, p["material"])); continue
        if p["inst"] is not None and heat is None:
            k, m = p["inst"]; M[:3, :4] = m
            if k not in meshes: meshes[k] = (*Q[k], None, None)
        else: meshes[k] = (v, f, heat, None)
        items.append((p["id"], k, T @ M, p["material"]))
    return items, meshes
def args(a=None):
    q = argparse.ArgumentParser(); q.add_argument("out"); [q.add_argument("--" + k, default=d, type=t) for k, d, t in (("mods", "", str), ("only", "", str), ("hide", "", str), ("keep", "", str), ("cut", "none", str), ("at", "", str), ("res", "1100x1300", str),
      ("az", 292., float), ("el", 14., float), ("size", 0., float), ("explode", 0., float), ("lens", 85., float), ("spp", 24, int), ("roll", 0., float), ("floor", 1, int), ("exposure", 0., float), ("threads", 0, int), ("margin", 1.08, float))]; q.add_argument("--final", action="store_true"); return q.parse_args(a)
def render(o):
    if not o.final and os.environ.get("SLOT_PRIO", "5") != "0":      # the box is shared: previews stay small so everybody gets a turn
        w, h = map(int, o.res.split("x")); k = min(1.0, (640000 / (w * h)) ** .5); o.res = f"{int(w*k)}x{int(h*k)}"; o.spp = min(o.spp, 12)
    items, meshes = scene(o)
    if not items: raise SystemExit("nothing to show")
    os.makedirs(f"{ROOT}/out/_scene", exist_ok=True); f = tempfile.mktemp(suffix=".pkl", dir=f"{ROOT}/out/_scene"); mats = sorted({i[3] for i in items}); pickle.dump(dict(items=[(a, b, c.tolist(), d) for a, b, c, d in items], meshes=meshes, materials={m: MATERIALS[m] for m in mats}, opt=vars(o)), open(f, "wb"))
    from slot import slot
    try:
        with slot():
            r = subprocess.run([os.environ.get("BPY") or sys.executable, f"{ROOT}/tools/render_scene.py", f], capture_output=True, text=True)
        msg = [l for l in r.stdout.splitlines() if l.startswith("LOOK")]; print("\n".join(msg) or r.stdout[-1500:] + r.stderr[-3000:])
    finally: os.remove(f)
if __name__ == "__main__": t = time.time(); render(args()); print(f"{time.time()-t:.0f}s")
