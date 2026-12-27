"""ONE COMMAND:  python build.py [--version vN --note "what changed"] [--reuse] [--no-pictures] [--final]
Builds every module in src/, checks the finished solids, writes out/engine.glb, out/parts.json, checks/report.json, versions/vN.*, and the pictures.
--reuse: take modules as last stored in out/_cache instead of rebuilding.  --final: the full 2400 px picture set."""
import sys, os, json, time, subprocess, shutil, re, argparse, collections
ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [ROOT + "/src", ROOT + "/tools"]; os.environ["PYTHONPATH"] = f"{ROOT}/src:{ROOT}/tools"
MODULES = ["chamber", "plug", "injector", "tp_fuel", "tp_lox", "valves", "lines", "structure", "harness"]
def main():
    q = argparse.ArgumentParser(); q.add_argument("--version", default=""); q.add_argument("--note", default=""); q.add_argument("--reuse", action="store_true"); q.add_argument("--no-pictures", action="store_true"); q.add_argument("--final", action="store_true"); a = q.parse_args()
    import buildmod, check, flood, glb; from common import MATERIALS, GROUPS, log_event; from slot import slot; t0 = time.time(); T = {}
    if a.version: open(f"{ROOT}/run/VERSION", "w").write(a.version)
    status = {}
    for m in MODULES:
        if not os.path.exists(f"{ROOT}/src/{m}.py"): status[m] = "no source yet"; continue
        if a.reuse and os.path.exists(f"{ROOT}/out/_cache/{m}.pkl"): status[m] = "reused"; continue
        r = subprocess.run([sys.executable, f"{ROOT}/tools/buildmod.py", m], capture_output=True, text=True); status[m] = "built" if r.returncode == 0 else "FAILED: " + (r.stdout + r.stderr)[-600:]; print(r.stdout.strip() or status[m], flush=True)
    T["build"] = round(time.time() - t0, 1); P, Q = buildmod.load([m for m in MODULES]); ids = [p["id"] for p in P]; names = [p["name"] for p in P]
    t = time.time()
    with slot(): C, touch = check.run(quiet=True)
    T["pairs"] = round(time.time() - t, 1); t = time.time()
    with slot():
        try: F = flood.main(0.5)
        except Exception as e: F = dict(passed=False, error=repr(e)[:300])
    T["flood"] = round(time.time() - t, 1); jargon = re.compile(r"\b(LOX|MFV|MOV|TBV|FTP|OTP|RDE|RDRE|GG|OD|ID|PCD|regen|manif\.|assy|brkt|TBD)\b"); W = dict(duplicate_names=[n for n, c in collections.Counter(names).items() if c > 1], jargon=[p["id"] for p in P if jargon.search(p["name"] + " " + p["function"])], no_text=[p["id"] for p in P if len(p["function"]) < 12],
         not_one_sentence=[p["id"] for p in P if p["function"].count(". ") > 0], unknown_material=[p["id"] for p in P if p["material"] not in MATERIALS], unknown_group=[p["id"] for p in P if p["group"] not in GROUPS]); W["passed"] = not any(W.values())
    import numpy as np; out = []
    from text_fixes import FUNCTION
    from common import kind_of
    for p in P: p["function"] = FUNCTION.get(p.get("kind") or kind_of(p["id"]), p["function"])
    for p in P:
        e = np.array(p["explode"], float); d = float(np.linalg.norm(e)); rho, col, *_ = MATERIALS[p["material"]]
        out.append(dict(id=p["id"], name=p["name"], group=p["group"], function=p["function"], material=p["material"], colour=list(col), column=p["group"], explode=[round(x, 2) for x in e], touches=sorted(touch[p["id"]]), mass_kg=round(p["volume"] * 1e-9 * rho, 5), volume_mm3=round(p["volume"], 2), bbox=[round(x, 2) for x in p["bbox"]], module=p["module"], notes=p["notes"], explode_distance_mm=round(d, 1), explode_direction=[round(x, 4) for x in (e / d if d else e)]))
    import explain; out = explain.merge(out, P, Q)
    json.dump(out, open(f"{ROOT}/out/parts.json", "w"), indent=1); G = glb.write(f"{ROOT}/out/engine.glb", P, Q); G["under_25_MB"] = G["megabytes"] < 25; group = collections.Counter(p["group"] for p in P); mat = collections.Counter(p["material"] for p in P)
    rep = dict(version=a.version or open(f"{ROOT}/run/VERSION").read().strip(), what="Display concept. Checks are on the finished solids. Performance figures are calculated, not tested.", modules=status, parts=len(P), parts_per_group=dict(group), materials=dict(mat), mass_kg=round(sum(o["mass_kg"] for o in out), 2), closed_solids=dict(not_one_body=[b for m in MODULES if os.path.exists(f"{ROOT}/out/_cache/{m}.pkl") for b in __import__("pickle").load(open(f"{ROOT}/out/_cache/{m}.pkl", "rb"))["bad"]]), overlap_contact=C, leak_test=F, wording=W, web_model=G, seconds=T)
    if os.path.exists(f"{ROOT}/checks/calcs.json"): rep["calculations"] = "checks/calcs.json (calculated, not tested)"
    rep["closed_solids"]["passed"] = not rep["closed_solids"]["not_one_body"]; rep["passed"] = bool(rep["closed_solids"]["passed"] and C["passed"] and F.get("passed") and W["passed"] and G["under_25_MB"] and not any(str(s).startswith("FAILED") for s in status.values()))
    json.dump(rep, open(f"{ROOT}/checks/report.json", "w"), indent=1, default=float)
    print(f"{len(P)} parts, {rep['mass_kg']} kg, {len(mat)} materials | overlaps {len(C['overlaps'])} floating {len(C['floating'])} declared-not-touching {len(C['declared_but_not_touching'])} loose clusters {len(C['separate_clusters'] or [])} | leak test {'PASS' if F.get('passed') else 'FAIL'} | wording {'PASS' if W['passed'] else 'FAIL'} | GLB {G['megabytes']} MB, {G['stored_triangles']} triangles | {T}", flush=True)
    if not a.no_pictures:
        import pictures; pictures.run(final=a.final)
    if a.version:
        v = a.version; os.makedirs(f"{ROOT}/versions", exist_ok=True); shutil.copy(f"{ROOT}/out/engine.glb", f"{ROOT}/versions/{v}.glb")
        if not a.no_pictures and os.path.exists(f"{ROOT}/out/hero.png"): shutil.copy(f"{ROOT}/out/hero.png", f"{ROOT}/versions/{v}.png"); shutil.copy(f"{ROOT}/out/cutaway.png", f"{ROOT}/versions/{v}_cutaway.png")
        s = dict(parts=len(P), mass_kg=rep["mass_kg"], overlaps=len(C["overlaps"]), floating=len(C["floating"]), loose_clusters=len(C["separate_clusters"] or []), leak_test="pass" if F.get("passed") else "fail", glb_MB=G["megabytes"], all_checks="pass" if rep["passed"] else "fail"); log_event("lead", "whole engine", "store_version", a.note or "stored", v, **s)
        f = f"{ROOT}/run/versions.json"; V = json.load(open(f)) if os.path.exists(f) else []; V = [x for x in V if x["version"] != v] + [dict(version=v, changed=a.note, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **s)]; json.dump(V, open(f, "w"), indent=1)
if __name__ == "__main__": main()
