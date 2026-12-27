"""Surfaces and studio light for Blender Cycles. make(name, density, rgb, metallic, roughness)."""
import bpy, math
def lin(c): return tuple((x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4) for x in c) + (1.0,)
class G:
    def __init__(s, name): s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear()
    def n(s, typ, inp={}, **kw):
        q = s.t.nodes.new("ShaderNode" + typ)
        for k, v in kw.items(): setattr(q, k, v)
        for k, v in inp.items():
            if hasattr(v, "links") or hasattr(v, "is_output"): s.t.links.new(v, q.inputs[k])
            else: q.inputs[k].default_value = v
        return q
def texture_class(n):
    n = n.lower()
    for k, c in (("printed", "printed"), ("casting", "cast"), ("tube", "tube"), ("foil", "foil"), ("blanket", "blanket"), ("braided", "braid"), ("loom", "braid"), ("copper alloy", "copper"), ("titanium", "bead"), ("anodised", "bead"), ("cobalt", "printed"), ("insulation", "plastic"), ("ptfe", "plastic"), ("ceramic", "plain"), ("graphite", "bead")):
        if k in n: return c
    return "machined"
def make(name, dens, rgb, metal, rough, final=False, cut=False):
    g = G(name + (" cut" if cut else "")); cl = "cut" if cut else texture_class(name); co = g.n("NewGeometry").outputs["Position"]
    def noise(scale, detail=3.0, stretch=None, r=0.6):
        v = co
        if stretch: v = g.n("Mapping", {"Vector": co, "Scale": stretch}).outputs[0]
        return g.n("TexNoise", {"Vector": v, "Scale": scale, "Detail": detail, "Roughness": r}).outputs["Fac"]
    def rng(x, a, b, c, d): return g.n("MapRange", {"Value": x, "From Min": a, "From Max": b, "To Min": c, "To Max": d}).outputs[0]
    base = g.n("RGB"); base.outputs[0].default_value = lin(rgb); col = base.outputs[0]
    # hand-worn unevenness: slow colour drift and patchy roughness
    big = noise(1.1, 4.0); one_ = g.n("ObjectInfo").outputs["Random"]; wide = .22 if cut else .10; col = g.n("HueSaturation", {"Color": col, "Value": g.n("Math", {0: rng(big, .3, .7, .92, 1.07) if not cut else 1.0, 1: g.n("MapRange", {"Value": one_, "To Min": 1 - wide, "To Max": 1 + wide}).outputs[0]}, operation="MULTIPLY").outputs[0]}).outputs[0]; ro = rng(noise(3.0, 5.0), .3, .7, max(rough - .07, .05), rough + .09); h, st, dist = None, 0.0, 0.01
    if cl == "printed": layers = g.n("TexWave", {"Vector": co, "Scale": 100.0, "Distortion": 1.0, "Detail": 2.0, "Detail Scale": 3.0}, bands_direction="Z").outputs["Fac"]; h = g.n("Math", {0: noise(75.0, 2.0), 1: layers, 2: .35}, operation="MULTIPLY_ADD").outputs[0]; st, dist = .16, .004
    elif cl == "cast": h = noise(34.0, 4.0); st, dist = .34, .010
    elif cl == "bead": h = noise(130.0, 2.0); st, dist = .12, .004
    elif cl == "copper": h = noise(60.0, 2.0, (1, 1, .12)); st, dist = .10, .004
    elif cl == "machined": h = noise(120.0, 1.0, (.15, .15, 1.6)); st, dist = .07, .003
    elif cl == "tube": h = noise(14.0, 3.0); st, dist = .05, .006
    elif cl == "foil":
        v = g.n("TexVoronoi", {"Vector": g.n("VectorMath", {0: co, 1: g.n("VectorMath", {0: g.n("TexNoise", {"Vector": co, "Scale": 6.0}).outputs["Color"], "Scale": .35}, operation="SCALE").outputs[0]}, operation="ADD").outputs[0], "Scale": 11.0}, feature="SMOOTH_F1").outputs["Distance"]; h = v; st, dist = .6, .03
    elif cl == "blanket": h = g.n("Math", {0: noise(9.0, 4.0), 1: noise(70.0, 2.0)}, operation="ADD").outputs[0]; st, dist = .8, .03
    elif cl == "braid":
        a = g.n("TexWave", {"Vector": co, "Scale": 30.0, "Distortion": .25}, bands_direction="DIAGONAL").outputs["Fac"]; b = g.n("TexWave", {"Vector": g.n("Mapping", {"Vector": co, "Scale": (1, 1, -1)}).outputs[0], "Scale": 30.0, "Distortion": .25}, bands_direction="DIAGONAL").outputs["Fac"]; h = g.n("Math", {0: a, 1: b}, operation="MAXIMUM").outputs[0]; st, dist = .35, .006
    elif cl == "cut": h = noise(90.0, 1.0, (1, 1, .08)); st, dist = .05, .003
    # tarnish and mottling, as seen on real engines: slow brown-grey patches, strongest on tubes, castings and printed metal
    if metal > .5 and not cut and cl in ("tube", "cast", "printed", "machined"):
        am = {"tube": .55, "cast": .60, "printed": .60, "machined": .28}[cl]; pt = rng(noise(1.7, 6.0, None, .68), .42, .68, 0.0, am); col = g.n("MixRGB", {"Fac": pt, "Color1": col, "Color2": (.42, .36, .30, 1) if cl != "printed" else (.55, .50, .46, 1)}, blend_type="MULTIPLY").outputs[0]
        ro = g.n("Math", {0: ro, 1: g.n("Math", {0: pt, 1: .22}, operation="MULTIPLY").outputs[0]}, operation="ADD").outputs[0]
    # heat tint: straw, bronze, purple, blue, then burnt grey, as thin oxide on hot metal
    if metal > .5 and not cut:
        q = g.n("Attribute", attribute_name="oxide").outputs["Fac"]; q = g.n("Math", {0: q, 1: g.n("Math", {0: noise(2.2, 4.0), 1: .22, 2: -.11}, operation="MULTIPLY_ADD").outputs[0]}, operation="ADD").outputs[0]; r = g.n("ValToRGB", {"Fac": q}); e = r.color_ramp.elements
        S = [(.12, (1, 1, 1)), (.30, (.98, .82, .52)), (.46, (.82, .52, .28)), (.58, (.52, .27, .36)), (.70, (.27, .28, .56)), (.82, (.35, .48, .62)), (1., (.36, .33, .32))]
        if cl == 'copper': S = [(.10, (1, 1, 1)), (.30, (.86, .74, .66)), (.46, (.66, .50, .46)), (.58, (.50, .36, .42)), (.70, (.40, .36, .47)), (.84, (.36, .37, .40)), (1., (.24, .22, .22))]      # copper browns, then maroon, then dull grey-black
        e[0].position, e[0].color = S[0][0], S[0][1] + (1,); e[1].position, e[1].color = S[-1][0], S[-1][1] + (1,)
        for p, c in S[1:-1]: x = e.new(p); x.color = c + (1,)
        col = g.n("MixRGB", {"Fac": 1.0, "Color1": col, "Color2": r.outputs[0]}, blend_type="MULTIPLY").outputs[0]
    if final:       # soft dirt and shade in corners, channels and between close parts, as on handled hardware
        ao = g.n("AmbientOcclusion", {"Distance": .05}, samples=4).outputs["AO"]; col = g.n("HueSaturation", {"Color": col, "Value": rng(ao, .15, .85, .45 if not cut else .85, 1.0)}).outputs[0]
    N = g.n("Bevel", {"Radius": .0035}, samples=6).outputs[0] if final else g.n("NewGeometry").outputs["Normal"]
    if h is not None: N = g.n("Bump", {"Height": h, "Strength": st, "Distance": dist, "Normal": N}).outputs[0]
    b = g.n("BsdfPrincipled", {"Base Color": col, "Metallic": metal, "Roughness": ro, "Normal": N}); g.n("OutputMaterial", {"Surface": b.outputs[0]}); return g.m
CUTS = {"k-500": (.40, .345, .245), "copper": (.56, .26, .15), "titanium": (.20, .23, .29), "printed": (.26, .255, .25), "718": (.36, .36, .35), "casting": (.42, .45, .48), "7075": (.46, .50, .55), "tube": (.42, .42, .41), "304l": (.40, .40, .39), "cobalt": (.20, .18, .185), "a286": (.30, .30, .31), "440c": (.52, .52, .53)}
def make_cut(name, dens, rgb, metal, rough, final=False):
    """Freshly sawn face: matt and in the metal's own hue, dark enough to stand off a white ground. Neighbouring parts differ slightly in tone so joints read."""
    c = next((v for k, v in CUTS.items() if k in name.lower()), tuple(x * .85 for x in rgb)); return make(name, dens, c, .25 if metal > .5 else 0., .48, final, cut=True)
def studio(sc, c, span, zfloor, cam_az, floor=True):
    """White studio: big soft boxes, dark flags between them so polished metal has something to reflect; soft shadow on a white floor."""
    w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (.62, .66, .72, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .24
    from mathutils import Vector
    def area(name, az, el, dist, sx, sy, power, col=(1, 1, 1)):
        L = bpy.data.lights.new(name, "AREA"); L.shape = "RECTANGLE"; L.size, L.size_y = sx * span, sy * span; L.energy = power * span * span * 10; L.color = col; ob = bpy.data.objects.new(name, L); a = cam_az + math.radians(az); e = math.radians(el)
        p = Vector(c) + Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * dist * span; ob.location = p; ob.rotation_euler = (p - Vector(c)).to_track_quat("Z", "Y").to_euler(); sc.collection.objects.link(ob); ob.visible_camera = False
    area("key", -50, 34, 1.7, .8, 1.5, 8.5, (1, .97, .93)); area("strip", 66, 10, 1.5, .22, 1.8, 6.5, (.90, .96, 1)); area("rim", 160, 32, 1.7, 1.0, 1.2, 7.0); area("top", 0, 86, 1.6, 1.1, 1.1, 4.0); area("front", 6, 16, 2.0, .5, 1.0, 1.7); area("low", -8, -30, 1.5, 1.2, .5, 1.3)
    def flag(az, sx, sy):
        me = bpy.data.meshes.new("flag"); x, y = sx * span / 2, sy * span / 2; me.from_pydata([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)], [], [(0, 1, 2, 3)]); ob = bpy.data.objects.new("flag", me); a = cam_az + math.radians(az); p = Vector(c) + Vector((math.cos(a), math.sin(a), 0)) * 1.75 * span; ob.location = p; ob.rotation_euler = (p - Vector(c)).to_track_quat("Z", "Y").to_euler()
        m = bpy.data.materials.new("flag"); m.use_nodes = True; m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.01, .01, .012, 1); me.materials.append(m); ob.visible_camera = False; ob.visible_shadow = False; ob.visible_diffuse = False; sc.collection.objects.link(ob)
    flag(30, .55, 2.2); flag(110, .7, 2.2); flag(-105, .7, 2.2)
    if floor:
        me = bpy.data.meshes.new("floor"); s = span * 6; z = zfloor - .012 * span; me.from_pydata([(-s, -s, z), (s, -s, z), (s, s, z), (-s, s, z)], [], [(0, 1, 2, 3)]); ob = bpy.data.objects.new("floor", me); m = bpy.data.materials.new("floor"); m.use_nodes = True; m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.85, .85, .86, 1); me.materials.append(m); sc.collection.objects.link(ob); ob.is_shadow_catcher = True
