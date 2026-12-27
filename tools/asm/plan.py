"""Words and grouping for tools/assembly.py. No geometry here: which parts are put together on the bench first (UNITS), what cannot move as a stiff body (FORMED, SPRINGY),
what is bought complete (BOUGHT), and in which order steps are PREFERRED. Whether a step is possible is decided by the test alone; a preference never overrules it."""
import re
import layout as L
def U(id, name, rx, parent="engine", centre=(0, 0), order=(), dirs=(), what=""): return dict(id=id, name=name, rx=re.compile(rx), parent=parent, centre=centre, order=[re.compile(o) for o in order], dirs=list(dirs), what=what)
# first match wins. Brackets in the pattern name the copies: (\d) gives one body per number, all copies are put together in the same steps
UNITS = [
 U("igniter", "Igniters", r"^in_ign(\d)_(?:body|plug|core|cap)$", parent="injector", order=["body", "core", "plug", "cap"]),
 U("injector", "Injector", r"^in_(?!seal_ch_)", order=["outer_housing", "inner_housing", "face_plate", "evening_ring", "cup", "divider", "post", "evening_plate", "seal_top", "closure$", "closure_bolt", "inner_screw", "ign\\d+_seal", "igniter@", "ign", "scroll", "runner", "port", "strut", "plug"]),
 U("chamber", "Chamber outer wall", r"^ch_(?!bolt|stud|nut|lownut|wire|top_seal|blank|lip)", order=["liner", "bond", "jacket", "flange", "tube", "ring_", "bracket", "brbolt", "pin", "strap", "strapbolt", "strapnut", "bleed"]),
 U("plug", "Inner wall and plug", r"^pl_(?!top_nut|top_seal)", order=["shell", "gallery", "frame", "liner_wall", "web", "liner_plug", "column", "liner_tip", "tip_body", "meter", "base", "sleeve", "standoff", "feed", "guide", "rod", "nut", "collector", "riser", "leg", "spider", "head", "flange"]),
 U("methane_pump", "Methane turbopump", r"^tf_", centre=(L.FTP_X, 0), order=["shaft", "centre_housing", "brg", "seal", "scroll", "impeller2", "front_plate", "stage", "impeller1", "crossover", "wear", "inlet_housing", "inducer", "turbine", "nozzle", "stator", "disc", "tip_ring", "exhaust", "bolt", "drain", "cap", "plate"]),
 U("oxygen_pump", "Oxygen turbopump", r"^to_", centre=(L.OTP_X, 0), order=["shaft", "seal_housing", "bearing", "lab", "carbon", "ring", "volute", "impeller", "inducer", "inlet_housing", "nozzle", "turbine", "exhaust", "screw", "tube", "fitting", "cap", "plug", "jacket"]),
 U("oxygen_valve", "Main oxygen valve", r"^vo_", centre=(170, -132), order=["body", "ball", "seat", "bonnet", "lip", "lantern", "gland", "shaft", "gearbox", "brg", "worm", "wheel", "carrier", "planet", "sun", "motor", "stator", "rotor", "cover", "pos", "bell", "board", "plug"]),
 U("methane_valve", "Main methane valve", r"^vf_", centre=(-170, -132), order=["body", "seat", "poppet", "bonnet", "lip", "cylinder", "piston", "spring", "cap", "tie", "pilot", "plug"]),
 U("bypass_valve", "Turbine bypass valve", r"^vb_", centre=(84, 176), order=["body", "seat", "plug", "bonnet", "lip", "gland", "key", "motor_base", "stator", "nut", "screw", "rotor", "brg", "motor_top", "motor_bolt", "top_cap", "term", "sock", "bottom"]),
 U("gimbal", "Gimbal joint", r"^st_(?:gimbal_(?!post)|liner_|gret_|boot_)", order=["ball", "liner", "socket", "retainer", "bolt", "boot"]),
 U("steering_motor", "Steering actuators", r"^st_act(\d)_(?!bracket|br_bolt|wire|pin_|race_lo|race_up)", order=["housing", "screw", "nut", "brg", "rod", "wiper", "nose", "key", "case", "gear", "motor", "stator", "rotor", "shaft", "lid", "cover", "plug", "lvdt", "jam", "eye"]),
 U("pump_tie", "Pump tie rods", r"^st_([fo])tp_tie(\d)_(?:body|end\d|race\d|nut\d)$", order=["body", "nut", "end"]),
 U("valve_stay", "Valve stays", r"^st_(m[fo]v)_stay_(?:body|end\d|race\d|nut\d)$", order=["body", "nut", "end"]),
 U("side_shield", "Side heat shields", r"^st_shield(\d)_(?:sheet|felt|foil)$", order=["sheet", "felt", "foil"]),
 U("ground_strap", "Ground straps", r"^st_strap(\d)(?:_lug\d)?$"),
 U("controller", "Engine controller", r"^hw_(?:box_(?!fix)|j_\w+?_(?:shell|insert|pin\d+|screw\d+|cap)$)", centre=(0, 120), order=["housing", "backplane", "rail", "guide", "edge", "chip", "cap", "board", "shell", "insert", "pin", "screw", "gasket", "lid", "plate"]),
 U("cable_plug", "Cable plugs for the controller", r"^hw_j_([a-z]+)_(?:plug|ring)$", centre=(0, 120), order=["plug", "ring"]),
 U("igniter_box", "Igniter boxes", r"^hw_ex(\d)_(?:housing|lid|screw\d+|core|coil|board|tower|socket)$", order=["housing", "core", "coil", "board", "tower", "lid", "screw", "socket"]),
 U("pressure_sensor", "Pressure sensors", r"^hw_press(\d+)_(?:body|cell|board|nut|washer|cover)$", order=["body", "cell", "board", "nut", "cover", "washer"]),
 U("temperature_probe", "Temperature probes", r"^hw_temp(\d+)_(?:body|clamp|probe|washer)$", order=["body", "probe", "clamp", "washer"]),
 U("vibration_sensor", "Vibration sensors", r"^hw_vibra(\d+)_(?:body|crystal|nut|washer|cover)$", order=["body", "crystal", "nut", "cover", "washer"]),
 U("speed_sensor", "Speed sensors", r"^hw_speed(\d+)_(?:body|lock|magnet|coil|washer|cover)$", order=["body", "magnet", "coil", "cover", "lock", "washer"]),
 U("vehicle_socket", "Vehicle socket", r"^hw_veh_(?:shell|insert|pin\d+|cap)$", order=["shell", "insert", "pin", "cap"]),
 U("service_plate", "Service plates", r"^ln_(p[omst])_(?:plate|union\d+|locknut\d+|cap\d+)$", order=["plate", "union", "locknut", "cap"]),
 U("methane_inlet", "Methane inlet line", r"^(?:ln_if_|ln_j_fp_in_(?:flange|seal))", centre=(L.FTP_X, 0), order=["flange", "low_yoke", "straightener", "bellows", "top_yoke", "tank", "ring", "pin"]),
 U("oxygen_inlet", "Oxygen inlet line", r"^(?:ln_io_|ln_j_op_in_(?:flange|seal))", centre=(L.OTP_X, 0), order=["flange", "low_yoke", "straightener", "bellows", "top_yoke", "tank", "ring", "pin"]),
]
# pipes: every run of ln_ parts joined by welds becomes one unit; named after the pieces in it
SPOOLS = [("ln_tee", "Cold methane feed pipes"), ("ln_fj", "Plug feed pipe, second half"), ("ln_y", "Warm methane collector pipes"), ("ln_rj", "Plug return pipe, second half"), ("ln_fa_pipe", "Methane pump to main valve pipe"), ("ln_oa_pipe", "Oxygen pump to main valve pipe"), ("ln_ob_pipe", "Oxygen valve to injector pipe"),
          ("ln_xa_pipe", "Turbine crossover duct, first half"), ("ln_xb_pipe", "Turbine crossover duct, second half"), ("ln_bb_pipe", "Turbine bypass return pipe"), ("ln_ba_pipe", "Turbine bypass supply pipe"), ("ln_sw", "Injector feed bellows piece"), ("ln_ro", "Outer wall riser"), ("ln_ri", "Plug return pipe"), ("ln_ft", "Methane turbine inlet pipe")]
PORT_DIRS = {k: p["dir"] for k, p in L.PORTS.items()}
# order in which the whole engine is PREFERRED to grow
ENGINE_ORDER = [r"^chamber", r"^plug", r"^ch_lip_seal", r"^ch_lip$", r"^ch_lip", r"^ch_top|^ch_blank", r"^pl_top_seal|^in_seal", r"^ch_stud", r"^ch_lownut", r"^injector", r"^pl_top", r"^ch_(bolt|nut|wire)", r"^spool_(fj|rj)", r"^ln_j_ji", r"^st_cone", r"^st_foot", r"^side_shield", r"^st_shield",
 r"^st_gimbal_post|gpost", r"^gimbal", r"^hw_ex._bracket", r"^igniter_box", r"^hw_ex._bolt", r"^st_.tp_.*(bracket|fork)$", r"^st_.tp_lo", r"^st_box_cushion", r"^st_box_tray", r"^st_box_carrier", r"^st_box_iso", r"^st_box", r"^pump_tie", r"^st_.tp_tie", r"^methane_pump", r"^oxygen_pump", r"^st_.tp_up", r"^st_.tp",
 r"^st_m.v_arm|^st_tbv_arm", r"^st_(m.v|tbv)_foot", r"^valve_stay", r"^st_m.v_stay", r"^methane_valve", r"^oxygen_valve", r"^bypass_valve", r"^st_(m.v|tbv)_pad", r"^st_m.v|^st_tbv", r"^ln_v._seal", r"^spool_tee", r"^spool_y", r"^spool_xa", r"^spool_sw", r"^spool_ob", r"^spool_oa", r"^spool_fa", r"^spool_bb", r"^spool",
 r"^ln_v", r"^st_frame", r"^st_veh", r"^st_saddle_._in", r"_inlet@", r"^ln_j_", r"^ln_.*_cushion", r"^ln_.._arm_..$|^ln_.._tie_\w+?$", r"^ln_(d#|o|s|tp)", r"^ln_g", r"^service_plate", r"^ln_", r"^st_act._bracket", r"^st_act#_br", r"^st_act._race", r"^steering", r"^st_act#_pin_lo", r"^st_frame", r"^st_act", r"^st_veh", r"^ground_strap", r"^st_strap", r"^st_saddle", r"^st_lift|^st_clip", r"^st_",
 r"^controller", r"^hw_box_fix", r"^igniter_box", r"^hw_ex", r"_sensor|probe", r"^hw_veh_bracket", r"^hw_veh_ring", r"^vehicle", r"^hw_veh", r"^cable_plug", r"^hw_sk", r"^hw_clip.*base", r"^hw_clip#$", r"^hw_clip", r"^hw_"]
ENGINE_ORDER = [re.compile(x) for x in ENGINE_ORDER]
# cannot arrive as a stiff body
FORMED = [(re.compile(rx), why) for rx, why in [
 (r"_bond$", "a layer grown on the copper wall, not a loose part"),
 (r"_braze", "metal melted into the joint"),
 (r"_weld|_girth|_seam|^pl_weld", "weld metal laid down on the joint"),
 (r"winding|_coil\d*$", "wire wound on, turn by turn"),
 (r"^hw_c_|^hw_(?:left|right)_(?:wire|core|filler)|_lead$|^hw_\w+?_wire\d*$|^hw_joint|^hw_tie", "a cable or cable sleeve, laid by hand and bent as it goes"),
 (r"lockwire|lipwire|_wire\d*$", "soft wire, threaded through the bolt heads and twisted"),
 (r"_boot$|_band$|_band\d$|^hw_\w+_label$", "a soft sleeve or a thin band, closed round the parts where it sits"),
 (r"foil|blanket|jacket_|_jacket$|_braid|st_strap\d$|heat_blanket", "a soft wrap or braid, laid round the parts where it sits")]]
FORMED_NOT = re.compile(r"^tf_heat_blanket$|_blanket\d_band|st_shield|ch_jacket$|^st_boot_band")
# stiff in the picture, but in truth they spring open, stretch or squeeze by more than the test allows
SPRINGY = re.compile(r"_pin\w*_l$|oring|_lip\d|_lip$|_lip_spring|_clip$|piston_seal|piston_guide|_garter|_wiper|retain(?:er|ing)?_ring|_clamp$|cushion|^hw_clip\d+$|_boot|_foil|spring|carbon_[ab]\d|_brg_shim|p_clip|_strap|band|bellows")
THREADED = re.compile(r"bolt|screw|nut\d*$|_plug\d*$|_cap\d*$|stud|locknut|_union|fitting|_jam|_rod\d$|_gland|_blank|_nut|iso_|fix\d")
SMALL = re.compile(r"bolt|screw|nut|pin|washer|stud|ball|blade|post_|cup_|vane|chip|cap\d|_key|web|leg|riser|strut|guide|standoff|runner|tube\d|strap|bracket\d|carbon_[ab]\d|magnet\d|planet|balls|lug|pinlock|cushion|clip|lock")
# bought complete: one body for the model's order; how the balls get between the rings is not shown
BOUGHT = [(re.compile(rx), nm) for rx, nm in [(r"^(tf_brg\d)_(?:inner|outer|cage|ball\d+)$", "bearing"), (r"^(to_bearing_[abc])_(?:inner|outer|cage|ball\d+)$", "bearing"), (r"^(v[ob]_brg_\w)_(?:in|out|balls)$", "bearing"), (r"^(st_act\d_mbrg\d)", "bearing"),
          (r"^(st_act\d_brg)_(?:out|in)$|^(st_act\d_b)ball\d+$", "thrust bearing"), (r"^(st_act\d)_(?:screw|nut|ball\d+)$", "ball screw"), (r"^(st_\w+?_(?:tie\d|stay)_end)(\d)$|^(st_\w+?_(?:tie\d|stay)_)race(\d)$", "rod end"), (r"^(st_act\d_)(?:eye|race)_lo$", "rod end"),
          (r"^(to_(?:ox|he|me))_(?:tube|fitting)$|^(ln_[a-z]+\d*)_(?:pipe|fitting\d+)$", "tube with its nuts")]]
def bought(id):
    for rx, nm in BOUGHT:
        m = rx.match(id)
        if m:
            g = [x for x in m.groups() if x]
            if nm == "rod end" and "act" not in id: return id.replace("race", "end"), nm
            if nm == "rod end": return g[0] + "eye_lo", nm
            if nm == "thrust bearing": return id[:7] + "_brg", nm
            if nm == "tube with its nuts": return (g[0] + "_tube", nm) if re.match(r"to_|ln_(?:d|o|s)\d|ln_tp", id) else None
            return g[0] + ("_ballscrew" if nm == "ball screw" else ""), nm
def formed(id):
    if FORMED_NOT.search(id): return None
    return next((why for rx, why in FORMED if rx.search(id)), None)
def rank(order, key, default=None):
    r = next((k for k, o in enumerate(order) if o.search(key)), len(order) / 2 if default is None else default); k = key.split("~")[0]
    return r + (0.1 if re.search(r"_pin(?!lock)", k) else 0) + (-0.05 if re.search(r"_w$", k) else 0) + (0.2 if re.search(r"_l$|pinlock", k) else 0)      # pin, then its washer, then its lock pin
# screw pairs: turned along each other's thread, so a straight pull through the thread is not the test. (part, thread it turns in)
SCREW_PAIRS = [(re.compile(a), re.compile(b)) for a, b in [(r"^vo_worm$", r"^vo_wheel$"), (r"^vb_screw$", r"^vb_nut$"), (r"^vb_screw$", r"^vb_key$")]]
AXIS_ONLY = re.compile(r"bolt\w*$|screw(?!_ring)\w*$|(?:^|_)(?:lock|low)?nut(?:_top|_low)?\d*$|stud\d*$|_fix\d")
# faults looked at one by one and found real; everything else that is blocked counts as not settled. Both count as failed.
CONFIRMED = [(re.compile(a), b) for a, b in [(r"^st_act\d_housing$", "The groove for the sliding key stops 0.9 mm before the lower end of the housing, so the housing cannot slide over the ball nut with its key."),
    (r"^pl_web_lower\d$", "The corner of the web catches the plug frame ring by about 0.25 mm."), (r"^pl_frame_mid$", "It catches the corners of the lower webs by about 0.25 mm."), (r"^pl_frame_nut\d+$", "The nut catches the cone of the upper transfer gallery by about 0.2 mm."),
    (r"^in_post_", "The small fins near its lower end stand out further than the hole in the divider plate and the neck of the cup, and its head stops it from below."),
    (r"^in_cup_", "Its neck is narrower than the small fins near the lower end of the oxygen post, so it cannot slide over them."),
    (r"^tf_impeller\d_cover$", "The edges of the wheel's blades stand about 1 mm into the way of its bore."),
    (r"^hw_j_(?:left|right)_shell$", "Its flange runs into a raised part of the controller housing, 1.4 mm high.")]]
# the pipe builder's own ways in, tried with the others
import math as _m
_r = lambda a: (_m.cos(_m.radians(a)), _m.sin(_m.radians(a)), 0.0)
HINTS = dict(spool_tee=_r(222), spool_y=_r(134), spool_xa_pipe=(-.07, 1, -.14), spool_fa_pipe=(0, -1, 1), spool_oa_pipe=(1, 0, 0), spool_bb_pipe=_r(40), spool_sw=(1, 0, 0), spool_ob_pipe=(_r(310)[0], _r(310)[1], -1.0))
