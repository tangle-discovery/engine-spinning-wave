"""THE CONTRACT. Only the lead edits this file. Every number two subsystems share lives here and nowhere else.
Z up, millimetres. z=0 is the plane of the outer nozzle lip. Injector face at Z_FACE. Azimuth: 0 deg = +X (oxygen turbopump),
180 = -X (methane turbopump), 270 = -Y = FRONT of the engine (the camera side), 90 = back.
Concept: closed expander cycle. Liquid methane cools the outer wall and, in parallel, the plug and inner wall; the warmed methane drives
the methane turbine, then the oxygen turbine, then burns. No separate gas generator. Display concept: calculated, never tested."""
import math, numpy as np
# ---- design inputs (chosen, not derived)
PC_BAR = 40.0          # mean chamber pressure
MR = 3.0               # oxygen/methane by mass
F_TARGET = 25000.0     # N in vacuum
GAMMA_SHAPE = 1.20     # used ONLY for the plug outline below
# ---- ring chamber
RO, RI = 110.0, 92.0   # hot face radii of the outer and inner walls (ring gap 18 mm)
Z_FACE = 100.0         # injector face
R_LIP = 98.0           # outer lip radius at z=0
G_T = 6.5              # throat gap measured square to the flow
PLUG_LEN = 0.62        # fraction of the full-length plug that is kept (the tip is cut flat, base plate there)

def _pm(M, g=GAMMA_SHAPE): a = math.sqrt((g + 1) / (g - 1)); return a * math.atan(math.sqrt(M * M - 1) / a) - math.atan(math.sqrt(M * M - 1))
def _ar(M, g=GAMMA_SHAPE): return (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M * M)) ** ((g + 1) / (2 * (g - 1)))
def _contour():
    """Plug outline by Angelino's approximate method (G. Angelino, 'Approximate method for plug nozzle design', AIAA Journal 2(10), 1964)."""
    from scipy.optimize import brentq
    nu_e = 1.0
    for _ in range(60):                                     # throat area depends on the flow angle, which depends on the area ratio
        rp = R_LIP - G_T * math.cos(nu_e); At = math.pi * G_T * (R_LIP + rp); eps = math.pi * R_LIP ** 2 / At
        Me = brentq(lambda m: _ar(m) - eps, 1.01, 12); nu_e = _pm(Me)
    pts = []
    for M in np.linspace(1.0 + 1e-6, Me, 160):
        al = nu_e - _pm(M) + math.asin(1 / M); s = 1 - _ar(M) * M * math.sin(al) / eps
        l = R_LIP * (1 - math.sqrt(max(s, 0))) / math.sin(al); pts.append((R_LIP - l * math.sin(al), -l * math.cos(al)))
    return nu_e, Me, eps, At, np.array(pts)
NU_E, M_EXIT, EPS, A_THROAT, _P = _contour()                 # rad, -, -, mm2
RP_T, ZP_T = _P[0]                                           # plug side of the throat
_full = -_P[-1][1]; Z_TIP = -PLUG_LEN * _full                # plug is cut flat here
_dirn = np.array([-math.sin(NU_E), -math.cos(NU_E)])         # flow direction at the throat (r,z)
def _bez(a, b, c, d, n=26): t = np.linspace(0, 1, n)[:, None]; return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t ** 3 * d
OUTER_HOT = np.vstack([[RO, Z_FACE], _bez(np.array([RO, 44.0]), np.array([RO, 22.0]), np.array([R_LIP, 0.0]) - 13 * _dirn, np.array([R_LIP, 0.0]))])          # (r,z) from injector face down to the lip
INNER_HOT = np.vstack([[RI, Z_FACE], _bez(np.array([RI, 52.0]), np.array([RI, 30.0]), np.array([RP_T, ZP_T]) - 11 * _dirn, np.array([RP_T, ZP_T]))])         # from injector face down to the throat
_k = _P[:, 1] > Z_TIP; R_TIP = float(np.interp(-Z_TIP, -_P[:, 1], _P[:, 0]))
PLUG_HOT = np.vstack([_P[_k], [R_TIP, Z_TIP]])               # from the throat down the plug to its flat tip
INNER_ALL = np.vstack([INNER_HOT, PLUG_HOT[1:]])             # whole gas-side outline of inner wall + plug
def offset(line, d):
    """Outline moved d mm sideways. d>0: to the RIGHT of travel (for lines listed top to bottom that is towards the axis); d<0: away from the axis."""
    L = np.asarray(line, float); T = np.gradient(L, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.c_[T[:, 1], -T[:, 0]]
    return L + d * N
def r_outer(z): return float(np.interp(z, OUTER_HOT[::-1, 1], OUTER_HOT[::-1, 0]))
# ---- wall build-up, shared by chamber.py and plug.py
T_HOT = 1.0            # copper between gas and coolant
CH_DEPTH = 2.4         # cooling channel depth
N_CH_OUT, W_CH_OUT = 160, 2.2     # outer wall channels
N_CH_IN, W_CH_IN = 130, 2.2       # inner wall channels (the plug owner may halve the number further down where the ring gets small)
T_CLOSE = 3.0          # structural jacket behind the channels
# ---- injector stack (injector.py). The injector is a ring: hole through the middle, radius R_INJ_IN
R_INJ_IN, R_INJ_OUT = 76.0, 128.0
Z_INJ_TOP = 152.0
CH_FLANGE = dict(r0=114.0, r1=135.0, z0=88.0, z1=Z_FACE, pcd_r=129.5, bolt=5.0, n=48)     # chamber's top flange. Injector has a matching rim z 100..109, same circle
IN_FLANGE = dict(r0=74.0, r1=89.0, z0=88.0, z1=Z_FACE, pcd_r=79.5, bolt=4.0, n=36)        # inner wall's top flange (inside the ring), same idea
CONE_BASE = dict(r0=77.0, r1=91.0, z0=Z_INJ_TOP, z1=Z_INJ_TOP + 8, pcd_r=86.0, bolt=5.0, n=24)  # thrust cone foot sits on the injector top, start angle 7.5
OX_TORUS = dict(R=128.0, z=182.0, r=15.0)     # oxygen ring manifold over the injector, 18 curved runners down into the injector top at r=101
F_TORUS = dict(R=152.0, z=118.0, r=13.0)      # warm methane ring manifold round the injector, 24 short runners into its side
JI_TORUS = dict(R=136.0, z=18.0, r=10.5)      # cold methane ring manifold at the bottom of the outer wall
JO_TORUS = dict(R=139.8, z=64.0, r=12.3)      # warm methane collector at the top of the outer wall (grown by the chamber owner: its 22 mm port needs the area)
# ---- turbopumps: shaft axes vertical, pump inlet up, turbine down
FTP_X, OTP_X = -166.0, 166.0
TP_R = 56.0; TP_Z0, TP_Z1 = 206.0, 420.0      # body envelope radius and height (volute and ports may stand out to 66)
Z_VEH = 520.0                                 # tank-side interface height for the two inlet lines
GIMBAL_Z = 452.0                              # centre of the gimbal joint
# ---- ports: pos on the OWNER's flange face, dir pointing out of the owner. The owner supplies port_flange(PORTS[k]); lines.py supplies port_joint(...)
def _p(pos, dir, bore, owner, fluid): d = np.asarray(dir, float); return dict(pos=np.asarray(pos, float), dir=d / np.linalg.norm(d), bore=bore, owner=owner, fluid=fluid)
def _pol(r, a, z): a = math.radians(a); return (r * math.cos(a), r * math.sin(a), z)
def _dir(a, up=0.0): a = math.radians(a); return (math.cos(a), math.sin(a), up)
PORTS = {
 "FP_IN":  _p((FTP_X, 0, 424), (0, 0, 1), 44, "tp_fuel", "fuel"),     "OP_IN":  _p((OTP_X, 0, 424), (0, 0, 1), 44, "tp_lox", "lox"),
 "FP_OUT": _p((FTP_X - 34, -72, 348), (0, -1, 0), 22, "tp_fuel", "fuel"), "OP_OUT": _p((OTP_X + 34, -72, 348), (0, -1, 0), 26, "tp_lox", "lox"),
 "FT_IN":  _p((FTP_X - 34, 72, 246), (0, 1, 0), 30, "tp_fuel", "fuel"),  "FT_OUT": _p((FTP_X, 0, 200), (0, 0, -1), 34, "tp_fuel", "fuel"),
 "OT_IN":  _p((OTP_X + 34, 72, 246), (0, 1, 0), 34, "tp_lox", "fuel"),   "OT_OUT": _p((OTP_X, 0, 200), (0, 0, -1), 38, "tp_lox", "fuel"),
 "J_O_IN": _p(_pol(166, 225, 18), _dir(225), 16, "chamber", "fuel"),   "J_O_OUT": _p(_pol(168, 130, 64), _dir(130), 22, "chamber", "fuel"),
 "J_I_IN": _p((0, 0, 176), (0, 0, 1), 16, "plug", "fuel"),              "J_I_OUT": _p((34, 34, 176), (0, 0, 1), 22, "plug", "fuel"),
 "INJ_F_IN": _p((166, 0, 140), (0, 0, 1), 38, "injector", "fuel"),      "INJ_F_BYP": _p(_pol(181, 62, 118), _dir(62), 16, "injector", "fuel"),
 "INJ_OX_IN": _p(_pol(162, 310, 182), _dir(310), 26, "injector", "lox"),
 "MFV_IN": _p((-170, -132, 300), (0, 0, 1), 22, "valves", "fuel"), "MFV_OUT": _p((-170, -132, 236), (0, 0, -1), 22, "valves", "fuel"),
 "MOV_IN": _p((170, -132, 300), (0, 0, 1), 26, "valves", "lox"),   "MOV_OUT": _p((170, -132, 236), (0, 0, -1), 26, "valves", "lox"),
 "TBV_IN": _p((56, 176, 236), (-1, 0, 0), 16, "valves", "fuel"),  "TBV_OUT": _p((112, 176, 236), (1, 0, 0), 16, "valves", "fuel"),
 "F_TANK": _p((FTP_X, 0, Z_VEH), (0, 0, 1), 44, "lines", "fuel"),        "OX_TANK": _p((OTP_X, 0, Z_VEH), (0, 0, 1), 44, "lines", "lox"),
}
# ---- mounting pads: a flat face at pos, normal dir. The owner builds a pad w (sideways) x h (up/down) with 4 tapped holes d on a (w-14) x (h-14) pattern, 12 deep;
#      structure.py builds the bracket that lands on it and the bolts.
def _pad(pos, dir, w, h, d, owner): d0 = np.asarray(dir, float); return dict(pos=np.asarray(pos, float), dir=d0 / np.linalg.norm(d0), w=w, h=h, bolt=d, owner=owner)
PADS = {
 "FTP_UP": _pad((-103, 0, 384), (1, 0, 0), 44, 30, 6, "tp_fuel"), "FTP_LO": _pad((-103, 0, 268), (1, 0, 0), 44, 30, 6, "tp_fuel"),
 "OTP_UP": _pad((103, 0, 384), (-1, 0, 0), 44, 30, 6, "tp_lox"),  "OTP_LO": _pad((103, 0, 268), (-1, 0, 0), 44, 30, 6, "tp_lox"),
 "MFV": _pad((-148, -112, 268), (0.80, 0.60, 0), 34, 30, 5, "valves"), "MOV": _pad((148, -112, 268), (-0.80, 0.60, 0), 34, 30, 5, "valves"),
 "TBV": _pad((84, 152, 236), (0, -1, 0), 34, 28, 5, "valves"),
 "BOX": _pad((0, 96, 336), (0, 1, 0), 70, 60, 5, "structure"),          # structure builds this one; harness.py hangs the engine controller on it (box body y 96..150)
}
if __name__ == "__main__":
    print(f"flow angle {math.degrees(NU_E):.1f} deg, exit Mach {M_EXIT:.2f}, area ratio {EPS:.2f}, throat {A_THROAT:.0f} mm2, plug throat r {RP_T:.1f} z {ZP_T:.1f}, full plug {_full:.0f}, tip z {Z_TIP:.0f} r {R_TIP:.1f}")
    d = [min(np.linalg.norm(OUTER_HOT - q, axis=1)) for q in INNER_HOT]; print("ring gap along inner wall", np.round(d[1::3], 1), "max inner r", INNER_HOT[:, 0].max())
