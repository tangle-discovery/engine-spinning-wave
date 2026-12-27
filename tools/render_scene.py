"""Runs inside Blender's Python. Reads the scene file written by look.py. 1 Blender unit = 100 mm."""
import bpy, sys, pickle, math, time, numpy as np
from mathutils import Matrix, Vector
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surfaces
D = pickle.load(open(sys.argv[1], "rb")); o = D["opt"]; K = 0.01; t0 = time.time(); FINAL = o["final"]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
S = {k: surfaces.make(k, *v, final=FINAL) for k, v in D["materials"].items()}; CUT = {}
def cutmat(k):
    if k not in CUT: CUT[k] = surfaces.make_cut(k, *D["materials"][k], final=FINAL)
    return CUT[k]
data = {}; lo, hi = np.full(3, 1e9), np.full(3, -1e9)
def mesh(k, mat):
    if (k, mat) in data: return data[k, mat]
    v, f, heat, cutf = D["meshes"][k]; me = bpy.data.meshes.new(k); me.vertices.add(len(v)); me.vertices.foreach_set("co", (v * K).astype(np.float32).ravel()); me.loops.add(len(f) * 3); me.loops.foreach_set("vertex_index", f.astype(np.int32).ravel())
    me.polygons.add(len(f)); me.polygons.foreach_set("loop_start", np.arange(0, len(f) * 3, 3, dtype=np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(f), bool)); me.update()
    h = me.attributes.new("oxide", "FLOAT", "POINT"); h.data.foreach_set("value", heat if heat is not None else np.zeros(len(v), np.float32)); me.materials.append(S[mat])
    if cutf is not None and cutf.any(): me.materials.append(cutmat(mat)); me.polygons.foreach_set("material_index", cutf.astype(np.int32))
    me.set_sharp_from_angle(angle=math.radians(28)); data[k, mat] = me; return me
for pid, k, M, mat in D["items"]:
    ob = bpy.data.objects.new(pid, mesh(k, mat)); M = np.array(M); m = M.copy(); m[:3, 3] *= K; ob.matrix_world = Matrix(m.tolist()); sc.collection.objects.link(ob)
    v = D["meshes"][k][0]; b = np.array([[x, y, z] for x in (v[:, 0].min(), v[:, 0].max()) for y in (v[:, 1].min(), v[:, 1].max()) for z in (v[:, 2].min(), v[:, 2].max())]) @ M[:3, :3].T + M[:3, 3]; lo = np.minimum(lo, b.min(0)); hi = np.maximum(hi, b.max(0))
W, H = map(int, o["res"].split("x")); a, e = math.radians(o["az"]), math.radians(o["el"]); view = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
cam = bpy.data.cameras.new("cam"); cam.lens = o["lens"]; cam.sensor_width = 36; cam.sensor_fit = "VERTICAL"; cam.sensor_height = 36; C = bpy.data.objects.new("cam", cam); sc.collection.objects.link(C); sc.camera = C
right = np.array([-math.sin(a), math.cos(a), 0]); up = np.cross(view, right) * 1.0; tanv = 18 / o["lens"]; tanh = tanv * W / H
if o["at"] or o["size"]:
    at = np.array([float(x) for x in o["at"].split(",")]) if o["at"] else (lo + hi) / 2; dist = (o["size"] or np.linalg.norm(hi - lo)) / 2 / tanv
else:                                   # fit every mesh vertex box into the picture
    c8 = []
    for pid, k, M, mat in D["items"]:
        v = D["meshes"][k][0]; v = v[:: max(1, len(v) // 60)]; c8.append(v @ np.array(M)[:3, :3].T + np.array(M)[:3, 3])
    X = np.vstack(c8); at = (lo + hi) / 2; dist = np.linalg.norm(hi - lo) * 2
    for _ in range(30):
        q = X - at; d = dist - q @ view; u = q @ right / d / tanh; w = q @ up / d / tanv; s = max((u.max() - u.min()) / 2, (w.max() - w.min()) / 2) * o["margin"]
        at = at + right * (u.max() + u.min()) / 2 * dist * tanh + up * (w.max() + w.min()) / 2 * dist * tanv; dist *= s
pos = at + view * dist; Z = Vector(view); X_ = Vector(right); Y_ = Vector(up); R = Matrix((X_, Y_, Z)).transposed().to_4x4(); R.translation = Vector(pos * K); C.matrix_world = R; cam.clip_start = 0.01; cam.clip_end = 1000
if o["size"] and o["size"] < 260 and FINAL: cam.dof.use_dof = True; cam.dof.focus_distance = dist * K; cam.dof.aperture_fstop = 11 if o["size"] > 120 else 16
span = float(np.linalg.norm(hi - lo)); surfaces.studio(sc, (lo + hi) / 2 * K, span * K, float(lo[2]) * K, a, floor=bool(o["floor"]) and o["el"] > 0)
sc.render.engine = "CYCLES"; cy = sc.cycles; cy.device = "CPU"; cy.samples = o["spp"]; cy.use_adaptive_sampling = True; cy.adaptive_threshold = 0.012 if FINAL else 0.05; cy.use_denoising = True; cy.denoiser = "OPENIMAGEDENOISE"; cy.max_bounces = 8 if FINAL else 3; cy.glossy_bounces = 6 if FINAL else 3; cy.diffuse_bounces = 3 if FINAL else 1; cy.caustics_reflective = False; cy.sample_clamp_indirect = 6
if o["threads"]: sc.render.threads_mode = "FIXED"; sc.render.threads = o["threads"]
sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.film_transparent = True; sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"; sc.render.image_settings.color_depth = "16"
sc.view_settings.view_transform = "Filmic"; sc.view_settings.look = "High Contrast"; sc.view_settings.exposure = o["exposure"]; tmp = sys.argv[1] + ".png"; sc.render.filepath = tmp; bpy.ops.render.render(write_still=True)
im = bpy.data.images.load(tmp); im.colorspace_settings.name = "Non-Color"; px = np.empty(W * H * 4, np.float32); im.pixels.foreach_get(px); px = px.reshape(H, W, 4); os.remove(tmp)      # rows run bottom to top
yy, xx = np.mgrid[0:H, 0:W]; r = np.hypot((xx / W - .5) * 1.0, (yy / H - .52)); bg = np.clip(0.985 - 0.085 * np.clip(r - .25, 0, 1) ** 1.3 * 2, 0, 1)[..., None] * np.array([1, 1, 1.003]); al = px[..., 3:]; al = np.where((px[..., :3].max(2, keepdims=True) < .004) & (al < .985), al * .45, al); rgb = np.clip(px[..., :3] * al + bg * (1 - al), 0, 1)
px2 = np.clip(np.dstack([rgb, np.ones((H, W, 1))]), 0, 1).astype(np.float32); out = bpy.data.images.new("o", W, H); out.colorspace_settings.name = "Non-Color"; out.pixels.foreach_set(px2.ravel()); out.filepath_raw = os.path.abspath(o["out"]); out.file_format = "PNG"; out.save()
print(f"LOOK {o['out']} {W}x{H} {len(D['items'])} parts, {sum(len(m.polygons) for m in data.values())} stored triangles, box {np.round(lo).tolist()} {np.round(hi).tolist()}, {time.time()-t0:.0f}s in Blender")
