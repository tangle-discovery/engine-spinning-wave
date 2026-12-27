"""Second opinion on out/assembly.json with a different method: exact solids (manifold3d), a sample of the steps marked clear, positions along the way at random.
Reports the largest common volume of the moving body with anything already there, minus what they share at rest. It samples positions, so it can only find mistakes, not prove a step.
python checks/assembly_crosscheck.py [number of steps]"""
import sys, json, random, re, numpy as np, buildmod
from common import ROOT
P, _ = buildmod.load(); D = {p["id"]: p for p in P}; S = {}; sol = lambda i: S.setdefault(i, buildmod.to_solid(D[i])); d = json.load(open(f"{ROOT}/out/assembly.json")); random.seed(7); N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
benches = [("engine", d["steps"])] + [(b["id"], b["steps"]) for b in d["subassemblies"] if b["copies"] == 1]; jobs = [(b, k, st) for b, st in benches for k, e in enumerate(st) if e["clear"] == "clear" and k]; random.shuffle(jobs); out = []
for b, k, st in jobs[:N]:
    e = st[k]; there = [p for q in st[:k] for p in q["parts"]]; M = e.get("moves") or [dict(parts=e["parts"], **{"from": e["from"]}, path=e.get("path"))]; m = random.choice(M); mv = random.sample(m["parts"], min(3, len(m["parts"]))); f = np.array(m["from"], float); path = m.get("path"); worst = (0, None, None)
    pts = [f * t for t in (random.uniform(.3, 3), random.uniform(3, 20), random.uniform(20, 120))] if not path else [np.array(path[1]) * random.random(), np.array(path[1]) * random.random(), np.array(path[1]) + f * random.uniform(0, 12), np.array(path[1]) + f * random.uniform(12, 80)]
    if not e.get("moves") and len(e["parts"]) > 1: there = [p for p in there]
    for i in mv:
        bi = np.array(D[i]["bbox"])
        for v in pts:
            t = sol(i).translate(tuple(map(float, v)))
            for p in there:
                q = D[p]["bbox"]
                if np.all(bi[:3] + v < q[3:]) and np.all(bi[3:] + v > q[:3]):
                    x = (t ^ sol(p)); vol = x.volume()
                    if vol > 0.5: h = 2 * vol / max(x.surface_area(), 1e-9); r = (sol(i) ^ sol(p)).volume(); worst = max(worst, (round(vol - r, 2), round(h, 3), f"{i} in {p} at {np.round(v, 1).tolist()}"), key=lambda z: z[0])
    out.append(dict(step=e["n"], bench=b, title=e["title"], extra_common_volume_mm3=worst[0], mean_depth_mm=worst[1], where=worst[2]))
bad = [o for o in out if o["extra_common_volume_mm3"] > 0.5 and (o["mean_depth_mm"] or 0) > 0.1]
json.dump(dict(what=__doc__, steps_sampled=len(out), suspicious=bad, all=out), open(f"{ROOT}/checks/assembly_crosscheck.json", "w"), indent=1); print(len(out), "clear steps sampled,", len(bad), "suspicious"); [print("  ", o) for o in bad]
