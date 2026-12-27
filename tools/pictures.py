"""The picture set. quick: hero + cutaway at 1100 px; final: everything at 2400 px wide."""
import os, sys, time
from common import ROOT, log_event
import look
SET = {
 "hero":        "--az 291 --el -7 --res 2400x2900",                                                # a little from below, so the ring gap and the plug are seen
 "hero_high":   "--az 291 --el 13 --res 2400x2900",
 "cutaway":     "--az 283 --el 9 --cut half:270 --res 2400x2700",
 "exploded":    "--az 291 --el 10 --explode 1.0 --res 2400x3000",
 "close_ring":  "--mods chamber,plug,injector --az 285 --el 12 --cut half:270 --at 101,0,86 --size 150 --res 2400x1800",      # ring gap, injector elements and both cooled walls in section
 "close_plug":  "--mods chamber,plug,injector,lines,harness --az 285 --el -20 --at 0,-20,-40 --size 340 --res 2400x1800",
 "close_pump":  "--mods tp_lox,lines,structure --az 275 --el 8 --cut half:270 --at 166,0,300 --size 235 --res 2400x2000",
 "close_front": "--az 268 --el 10 --at 20,-90,285 --size 300 --res 2400x1800",
}
def run(final=False, only=None, scale=None):
    for k, a in SET.items():
        if (only and k not in only) or (not final and not only and k not in ("hero", "cutaway")): continue
        w = a.split(); i = w.index("--res") + 1; x, y = map(int, w[i].split("x")); s = scale or (1 if final else 900 / 2400); w[i] = f"{int(x*s)}x{int(y*s)}"; t = time.time()
        o = look.args([f"{ROOT}/out/{k}.png", *w, "--spp", "96" if final else "16", *(["--final"] if final else [])]); look.render(o); print(k, f"{time.time()-t:.0f}s", flush=True)
if __name__ == "__main__": run("--final" in sys.argv, [a for a in sys.argv[1:] if not a.startswith("--")] or None)
