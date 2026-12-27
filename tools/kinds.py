"""python tools/kinds.py [module ...]  -> the unique parts of each module with count, size, mass and what is still unexplained in src/why/<module>.py"""
import sys, os, importlib.util, collections, numpy as np, buildmod
from common import MATERIALS, kind_of, ROOT
FIELDS = ("purpose", "how_it_fits", "why_this_design", "rejected", "material_why", "dimensions")
def why(mod):
    f = f"{ROOT}/src/why/{mod}.py"
    if not os.path.exists(f): return {}
    s = importlib.util.spec_from_file_location("why_" + mod, f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m.WHY
def kinds(mods=None):
    P, _ = buildmod.load(mods); K = collections.OrderedDict()
    for p in P: K.setdefault((p["module"], p.get("kind") or kind_of(p["id"])), []).append(p)
    return K
if __name__ == "__main__":
    tot = miss = 0
    for (mod, k), ps in kinds(sys.argv[1:] or None).items():
        w = why(mod).get(k, {}); m = [f for f in FIELDS if not w.get(f)]; tot += 1; miss += bool(m); b = np.array(ps[0]["bbox"]); v = [p["volume"] for p in ps]
        if m and sys.argv[1:]: print(f"{k} x{len(ps)} '{ps[0]['name']}' {ps[0]['material']} {np.round(b[3:]-b[:3],1).tolist()} mm {ps[0]['volume']*1e-6*MATERIALS[ps[0]['material']][0]:.1f} g" + (f" SIZES DIFFER {min(v):.0f}..{max(v):.0f} mm3" if max(v) > 1.05 * min(v) else "") + f" missing: {', '.join(m) if len(m)<6 else 'all'}")
    print(f"{tot} unique parts, {miss} not fully explained")
