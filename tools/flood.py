"""Leak test, improved from the first kit (tools/floodcheck.py there): every solid is filled into a grid of vertical lines STEP mm apart; empty stretches
that overlap in neighbouring lines join. A fluid must reach all its ports and must not reach the outside or the other fluid.
A passage must be open over a 2x2 square of lines to count, so gaps between touching facets do not read as leaks. Openings wider than about
2 x STEP are always seen; running clearances and seal leakage narrower than STEP are NOT tested. Connection test, not a tightness test.
python tools/flood.py [--step 0.5] [--fluid lox]"""
import sys, json, time, numpy as np, trimesh
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import layout as L, floodcheck as K, buildmod
def cone_plug():
    """Closes the ring throat, where the burnt gas is meant to leave: a thick conical band across it."""
    a = np.array([L.R_LIP, 0.0]); b = np.array([L.RP_T, L.ZP_T]); d = L._dirn; u = (b - a) / np.linalg.norm(b - a); q = [a - u * .6 - d * 1.5, b + u * .6 - d * 1.5, b + u * .6 - d * 3.5, a - u * .6 - d * 3.5]
    from common import rev
    return buildmod.mesh_np(rev([tuple(x) for x in q]))
def main(step=0.5, extra=None):
    K.STEP = step; K.MIN_OPEN = step; P, _ = buildmod.load(); M = {p["id"]: (p["v"].astype(float), p["f"]) for p in P}
    from common import rev, cyl
    # plug between the two fluids at the injector face: a thin ring just under the face, where they are meant to meet
    M["_plug_face"] = buildmod.mesh_np(rev([(L.RI - .5, L.Z_FACE - 2.5), (L.RO + .5, L.Z_FACE - 2.5), (L.RO + .5, L.Z_FACE + .05), (L.RI - .5, L.Z_FACE + .05)]))
    M["_plug_throat"] = cone_plug()
    for k in ("F_TANK", "OX_TANK"): p = L.PORTS[k]; M["_plug_" + k] = buildmod.mesh_np(cyl(p["bore"] / 2 + 3, 0, 4).translate((p["pos"][0], p["pos"][1], p["pos"][2] - .02)))
    pr = {k: p["pos"] - 3.0 * p["dir"] for k, p in L.PORTS.items()}
    order = {"lox": [k for k in ("OX_TANK", "OP_IN", "OP_OUT", "MOV_IN", "MOV_OUT", "INJ_OX_IN")], "fuel": ["F_TANK", "FP_IN", "FP_OUT", "MFV_IN", "MFV_OUT", "J_O_IN", "J_I_IN", "J_O_OUT", "J_I_OUT", "FT_IN", "FT_OUT", "OT_IN", "OT_OUT", "INJ_F_IN", "INJ_F_BYP", "TBV_IN", "TBV_OUT"]}
    # extra probes each module declares: PROBES = {"lox": {"name": (x,y,z)}, "fuel": {...}}
    import importlib, glob, os; caps = []
    for f in glob.glob(f"{buildmod.ROOT}/out/_cache/*.pkl"):
        if os.path.basename(f).startswith("tmp"): continue
        try:
            mod = importlib.import_module(os.path.basename(f)[:-4]); q = getattr(mod, "PROBES", {})
            # drains and purges end in open air on purpose: CAPS = [dict(pos=open end, dir=outward, r=radius to cover, why="plain words")] closes them for the test
            for i, c in enumerate(getattr(mod, "CAPS", [])): from common import put; M[f"_cap_{mod.__name__}_{i}"] = buildmod.mesh_np(put(cyl(c["r"], -.05, 2.5), c["pos"], c["dir"])); caps.append(dict(module=mod.__name__, why=c.get("why", ""), at=[round(float(x), 1) for x in c["pos"]]))
        except Exception as e: print("probes of", f, "not read:", e); continue
        for fl, d in q.items():
            for n, x in d.items(): pr[n] = np.array(x, float); order[fl].append(n)
    r = K.run(M, pr, order, [], "engine"); r["closed_on_purpose"] = caps + [dict(why="ring throat, injector face and the two tank-side ends are closed with virtual plugs")]; return r
if __name__ == "__main__":
    from slot import slot
    st = float(sys.argv[sys.argv.index("--step") + 1]) if "--step" in sys.argv else 0.5; t = time.time()
    with slot(): r = main(st)
    for k, f in r["fluids"].items():
        print(f"{k}: {'PASS' if f['passed'] else 'FAIL'}  volume {f['volume_cm3']} cm3  not reached {f['not_reached']}")
        if f["opens_to_outside"]: print("   opens to outside:", {x: f["opens_to_outside"][x] for x in ("exit_point", "next_points", "parts_near_exit")})
        for o, p in f["joined_with"].items(): print("   joined with", o, {x: p[x] for x in ("exit_point", "parts_near_exit", "start_of_route")})
    print(f"{time.time()-t:.0f}s"); json.dump(r, open(f"{buildmod.ROOT}/checks/flood.json", "w"), default=float)
