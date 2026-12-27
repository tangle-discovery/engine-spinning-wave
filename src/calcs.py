"""Textbook estimates for the rotating detonation engine DISPLAY concept. Never built, never fired: everything here is calculated, not tested.
run() -> dict and writes checks/calcs.json (list of items).  python src/calcs.py  runs the estimates, prints them, then runs the unit tests below.
SI inside, except where a name says otherwise. Geometry comes only from layout.py (millimetres there)."""
import os, sys, json, math, functools, unittest
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import brentq, root, minimize_scalar
import layout as L
from common import log_event, ROOT, MATERIALS
import CoolProp.CoolProp as CP

STATUS = "calculated, not tested"; G0 = 9.80665; RU = 8.314462618; PA = 101325.0; MM = 1e-3
ITEMS = []; _LAST = {}
def item(name, value, units, formula, source, inputs, caveat):
    if isinstance(value, (float, np.floating)): value = float(f"{value:.5g}")
    ITEMS.append(dict(name=name, value=value, units=units, formula=formula, source=source, inputs=inputs, status=STATUS, caveat=caveat)); return value

# ---- sources. "Not opened": the page fetcher was blocked for every site, so only search results (title, authors, short excerpts) were seen.
S_SUTTON = "G. P. Sutton and O. Biblarz, Rocket Propulsion Elements, 7th ed., 2001 (book exists, search result seen; source not opened, equation written from memory)"
S_THERMO = "Element balance and equilibrium constants as in S. Gordon and B. J. McBride, NASA RP-1311, 1994 (source not opened; search did not return it); gas data in the 7-coefficient NASA form, typed from memory and checked here against CoolProp up to 1900 K"
S_BYK = "F. A. Bykovskii, S. A. Zhdan, E. F. Vedernikov, Continuous Spin Detonations, Journal of Propulsion and Power 22(6), 1204-1216, 2006 (existence confirmed; source not opened; the (12 +/- 5) and 0.2 factors were seen only as quoted by later theses, the factor 7 for wave spacing is from memory)"
S_CELL = "S. A. Schumaker, A. M. Knisely, J. L. Hoke, K. D. Rein, Methane-oxygen detonation characteristics at elevated pre-detonation pressures, Proceedings of the Combustion Institute 38, 2021 (source not opened; search excerpt gives about 3.5 mm at 1 atmosphere, 0.9 mm at 540 kPa, tests from 101 to 1013 kPa)"
S_SMITH = "R. D. Smith and S. B. Stanley, Experimental Investigation of Rotating Detonation Rocket Engines for Space Propulsion, Journal of Propulsion and Power, doi 10.2514/1.B37959 (source not opened; search excerpt of the abstract: 60 to 72 % of ideal wave speed, 5 to 8 waves, 68 to 85 % of ideal sea-level rocket performance)"
S_BENN = "J. W. Bennewitz et al., Experimental validation of rotating detonation for rocket propulsion, Scientific Reports 13, 14204, 2023 (source not opened; search excerpt: waves at 65 to 75 % of the ideal speed, possible thrust gain quoted as up to about 10 %)"
S_CJ = "Ideal-gas Chapman-Jouguet relation as in J. H. S. Lee, The Detonation Phenomenon, 2008 (source not opened, equation written from memory)"
S_BARTZ = "D. R. Bartz, A Simple Equation for Rapid Estimation of Rocket Nozzle Convective Heat Transfer Coefficients, Jet Propulsion 27, 49, 1957 (existence confirmed; source not opened, equation written from memory)"
S_GNI = "V. Gnielinski, New equations for heat and mass transfer in turbulent pipe and channel flow, International Chemical Engineering 16, 1976; S. E. Haaland, Journal of Fluids Engineering 105, 1983 (sources not opened, equations written from memory)"
S_CP = "I. H. Bell et al., CoolProp, Industrial and Engineering Chemistry Research 53, 2014 (library run here; paper not opened)"
S_NASAHOT = "T. W. Teasley et al. (NASA), rotating detonation calorimeter papers, AIAA SciTech 2025 and NTRS 20240015029 and 20240016324 (sources not opened; search excerpts: 5-12 MW/m2 straight ring, 6-18 MW/m2 narrowed ring with the peak at the throat; one kerosene test similar to constant-pressure theory; injector-end heat flux about half the Bartz throat value in one methane study)"
S_PUMP = "D. K. Huzel and D. H. Huang, Design of Liquid Propellant Rocket Engines, NASA SP-125, 1967, and NASA SP-8107, Turbopump Systems for Liquid Rocket Engines, 1974 (both exist; sources not opened, relations written from memory)"
S_EXP = "Closed expander study, methane/oxygen, 3 tonnes-force, 30 bar: pump powers about 65 and 37 kW (search excerpt; an expander-cycle engine analysis, ResearchGate 268474834 or 389567632; source not opened, which of the two not confirmed)"
S_PIPE = "Rule-of-thumb ranges, not from an opened document (NASA SP-8123, Liquid Rocket Lines, Bellows, Flexible Hoses, and Filters, 1977 is the proper reference; source not opened)"

# ---- assumptions made here (not in the layout). Each is printed with the items that use it.
ETA_CSTAR, ETA_CF = 0.95, 0.97          # combustion and nozzle efficiency
ETA_PF, ETA_PO, ETA_T, ETA_M = 0.55, 0.62, 0.55, 0.97     # methane pump, oxygen pump, both turbines, mechanical
P_TANK, T_F, T_O = 3.0e5, 112.0, 91.0   # inlet pressure and temperatures at the pump inlets
DP_INJ = 0.20                           # injector pressure drop / chamber pressure
BYPASS = 0.10                           # share of warm methane that goes round the turbines for control
K_CU, ROUGH = 320.0, 10e-6              # copper alloy conductivity W/mK, channel roughness m
T_WALL_MAX = 800.0                      # K, sensible ceiling for a hot copper-alloy wall in this estimate
D_FP, D_OP, N_FP = 0.080, 0.075, 2      # impeller diameters and methane stages as chosen at the start
D_T = 0.080                             # turbine mean diameter ASSUMED to fit the 56 mm radius body
PSI = 0.50                              # impeller head coefficient g*H/u^2 (typical 0.4-0.6)

# ============================================================ 1. hot gas and nozzle
_SP = {"H2": ((0, 2, 0), (3.33727920, -4.94024731e-05, 4.99456778e-07, -1.79566394e-10, 2.00255376e-14, -950.158922, -3.20502331)),
 "O2": ((0, 0, 2), (3.28253784, 1.48308754e-03, -7.57966669e-07, 2.09470555e-10, -2.16717794e-14, -1088.45772, 5.45323129)),
 "H2O": ((0, 2, 1), (3.03399249, 2.17691804e-03, -1.64072518e-07, -9.70419870e-11, 1.68200992e-14, -30004.2971, 4.96677010)),
 "CO": ((1, 0, 1), (2.71518561, 2.06252743e-03, -9.98825771e-07, 2.30053008e-10, -2.03647716e-14, -14151.8724, 7.81868772)),
 "CO2": ((1, 0, 2), (3.85746029, 4.41437026e-03, -2.21481404e-06, 5.23490188e-10, -4.72084164e-14, -48759.1660, 2.27163806)),
 "OH": ((0, 1, 1), (3.09288767, 5.48429716e-04, 1.26505228e-07, -8.79461556e-11, 1.17412376e-14, 3858.65700, 4.47669610)),
 "H": ((0, 1, 0), (2.50000001, -2.30842973e-11, 1.61561948e-14, -4.73515235e-18, 4.98197357e-22, 25473.6599, -0.446682914)),
 "O": ((0, 0, 1), (2.56942078, -8.59741137e-05, 4.19484589e-08, -1.00177799e-11, 1.22833691e-15, 29217.5791, 4.78433864))}
_E = np.array([v[0] for v in _SP.values()], float); _C = np.array([v[1] for v in _SP.values()]); _W = _E @ np.array([12.011, 1.008, 15.999]) * 1e-3
_IB = [list(_SP).index(k) for k in ("CO", "H2", "H2O")]
M_CH4, M_O2 = 16.043e-3, 31.998e-3
def _cp(T): return _C[:, 0] + _C[:, 1] * T + _C[:, 2] * T ** 2 + _C[:, 3] * T ** 3 + _C[:, 4] * T ** 4
def _hrt(T): return _C[:, 0] + _C[:, 1] * T / 2 + _C[:, 2] * T ** 2 / 3 + _C[:, 3] * T ** 3 / 4 + _C[:, 4] * T ** 4 / 5 + _C[:, 5] / T
def _sr(T): return _C[:, 0] * math.log(T) + _C[:, 1] * T + _C[:, 2] * T ** 2 / 2 + _C[:, 3] * T ** 3 / 3 + _C[:, 4] * T ** 4 / 4 + _C[:, 6]
def equil(T, P, mr):
    """Equilibrium of methane/oxygen products at T, P. Element potentials: p_j = exp(sum a_ij pi_i - g_j/RT)."""
    nC, nO = 1 / M_CH4, 2 * mr / M_O2; t = np.array([4.0, nO / nC]); g = _hrt(T) - _sr(T); P0 = P / 1e5
    def F(p): x = np.exp(np.clip(_E @ p - g, -300, 80)); b = _E.T @ x; return [math.log(x.sum() / P0), math.log(b[1] / b[0] / t[0]), math.log(b[2] / b[0] / t[1])]
    for fr in ((.25, .15, .5), (.1, .02, .5), (.3, .3, .3), (.05, .002, .6)):
        s = root(F, np.linalg.solve(_E[_IB], np.log(np.array(fr) * P0) + g[_IB]), method="hybr", tol=1e-11)
        if max(map(abs, F(s.x))) < 1e-8: break
    else: raise RuntimeError(f"equilibrium not solved at {T} K {P} Pa")
    x = np.exp(_E @ s.x - g); y = x / x.sum(); W = float(y @ _W)
    return dict(T=T, P=P, y=y, W=W, h=float(y @ _hrt(T)) * RU * T / W, s=float(y @ (_sr(T) - np.log(np.maximum(x, 1e-300)))) * RU / W, rho=P * W / (RU * T), cpf=float(y @ _cp(T)) * RU / W)
def at_h(h, P, mr): return equil(brentq(lambda T: equil(T, P, mr)["h"] - h, 1000, 4800, xtol=1e-3), P, mr)
def at_s(s, P, mr): return equil(brentq(lambda T: equil(T, P, mr)["s"] - s, 700, 4800, xtol=1e-3), P, mr)
def h_reactants_liquid(mr): return (-89233.0 / M_CH4 + mr * -12979.0 / M_O2) / (1 + mr)       # liquids at their boiling points, J/kg
def h_reactants_gas(mr): return (-74600.0 / M_CH4) / (1 + mr)                                  # gases at 298 K
def cstar_ideal(T, W, g): R = RU / W; return math.sqrt(g * R * T) / (g * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1))))
def area_ratio(M, g): return (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M * M)) ** ((g + 1) / (2 * (g - 1)))
def cf_vac(eps, g):
    Me = brentq(lambda m: area_ratio(m, g) - eps, 1.0001, 15); pr = (1 + (g - 1) / 2 * Me * Me) ** (-g / (g - 1))
    return math.sqrt(2 * g * g / (g - 1) * (2 / (g + 1)) ** ((g + 1) / (g - 1)) * (1 - pr ** ((g - 1) / g))) + eps * pr, Me, pr

@functools.lru_cache(None)
def shifting(Pc, mr, eps):
    """Second route: chemistry stays in equilibrium all the way down the nozzle; no single gamma is used."""
    c = at_h(h_reactants_liquid(mr), Pc, mr)
    def flow(x): q = at_s(c["s"], Pc * x, mr); u = math.sqrt(max(2 * (c["h"] - q["h"]), 0)); return q, u, q["rho"] * u
    o = minimize_scalar(lambda x: -flow(x)[2], bounds=(0.45, 0.70), method="bounded", options=dict(xatol=1e-5)); th, ut, Gt = flow(o.x)
    xe = brentq(lambda x: Gt / flow(x)[2] - eps, 0.002, 0.3, xtol=1e-7); ex, ue, Ge = flow(xe)
    n = math.log(Pc / th["P"]) / math.log(c["rho"] / th["rho"])
    return dict(c=c, G=Gt, cstar=Pc / Gt, gam=n, pe=ex["P"], ue=ue, Cf=ue * Gt / Pc + eps * ex["P"] / Pc, Te=ex["T"])

@functools.lru_cache(None)
def nozzle():
    Pc, mr, eps, At = L.PC_BAR * 1e5, L.MR, L.EPS, L.A_THROAT * 1e-6; sh = shifting(Pc, mr, eps)
    Tc, W, g = 3400.0, 20.0e-3, 1.15                              # rounded textbook-type values; compared with the equilibrium solver in the items
    cs = ETA_CSTAR * cstar_ideal(Tc, W, g); Cfi, Me, pr = cf_vac(eps, g); Cf = ETA_CF * Cfi
    md = Pc * At / cs; Fv = Cf * Pc * At; Fs = Fv - PA * eps * At
    Te = Tc / (1 + (g - 1) / 2 * Me * Me); ue = Me * math.sqrt(g * RU / W * Te); md_id = Pc * At / cstar_ideal(Tc, W, g)
    return dict(Pc=Pc, Tc=Tc, W=W, g=g, cs=cs, cs_id=cs / ETA_CSTAR, Cf=Cf, Cfi=Cfi, Me=Me, pe=pr * Pc, md=md, mf=md / (1 + mr), mo=md * mr / (1 + mr), Fv=Fv, Fs=Fs, Iv=Fv / md / G0, Is=Fs / md / G0, At=At,
                Ae=eps * At, F_mom=ETA_CF * (md_id * ue + pr * Pc * eps * At), sh=sh, cpf=sh["c"]["cpf"])

def ring_gap(rz, other):
    """Smallest distance from a wall point to the other wall and the radius there (cone-frustum flow area)."""
    o = np.asarray(other); a, b = o[:-1], o[1:]; d = b - a; t = np.clip(((rz - a) * d).sum(1) / (d * d).sum(1), 0, 1); q = a + t[:, None] * d
    s = np.linalg.norm(q - rz, axis=1); i = int(s.argmin()); return float(s[i]), float(q[i, 0])

def nozzle_items():
    n = nozzle(); sh = n["sh"]; c = sh["c"]; inp = dict(chamber_pressure_bar=L.PC_BAR, oxygen_to_methane=L.MR, area_ratio=L.EPS, throat_mm2=L.A_THROAT, Tc_K=n["Tc"], molar_mass_g=n["W"] * 1e3, gamma=n["g"], combustion_efficiency=ETA_CSTAR, nozzle_efficiency=ETA_CF)
    st = "As if combustion were steady at constant pressure. Efficiencies are assumed, not known. Published methane/oxygen detonation tests reached well below ideal rocket performance (68 to 85 % at sea level in one paper)."
    item("Combustion temperature (table-type value)", n["Tc"], "K", "rounded typical value, not derived", S_SUTTON, inp, f"The printed table could not be opened. The equilibrium estimate made here gives {c['T']:.0f} K. A detonation has much hotter spots for microseconds.")
    item("Molar mass of the hot gas (table-type value)", n["W"] * 1e3, "g/mol", "rounded typical value, not derived", S_SUTTON, inp, f"Equilibrium estimate made here: {c['W']*1e3:.2f} g/mol.")
    item("Ratio of specific heats for the expansion (table-type value)", n["g"], "-", "rounded typical value, not derived", S_SUTTON, inp, f"Equilibrium estimate made here, chamber to throat: {sh['gam']:.3f}. The layout uses {L.GAMMA_SHAPE} for the plug outline only.")
    item("Combustion temperature, second route", c["T"], "K", "enthalpy of products = enthalpy of liquid methane and oxygen, products in equilibrium (8 gases)", S_THERMO, inp, "Own small solver, not NASA's program. Valid data range ends at 3500 K.")
    item("Nozzle area ratio", L.EPS, "-", "pi R_lip^2 / throat area", "src/layout.py", dict(R_LIP=L.R_LIP, G_T=L.G_T), "Whole lip disc counted as exit area.")
    g, r = ring_gap(np.array([L.R_LIP, 0.0]), L.INNER_ALL)
    item("Throat area", L.A_THROAT, "mm2", "pi G (R_lip + R_plug)", "src/layout.py", dict(gap_mm=L.G_T, R_LIP=L.R_LIP, R_plug=L.RP_T), f"Measured again from the drawn wall lines: {math.pi*g*(L.R_LIP+r):.0f} mm2. A gap error of 0.1 mm changes throat area and flow by {10/L.G_T:.1f} %.")
    item("Characteristic velocity", n["cs"], "m/s", "c* = eff sqrt(g R T) / (g (2/(g+1))^((g+1)/(2(g-1))))", S_SUTTON, inp, st + f" Ideal value by the second route: {sh['cstar']:.0f} m/s against {n['cs_id']:.0f} m/s here.")
    item("Thrust coefficient in vacuum", n["Cf"], "-", "eff [sqrt(2g^2/(g-1) (2/(g+1))^((g+1)/(g-1)) (1-(pe/pc)^((g-1)/g))) + eps pe/pc]", S_SUTTON, inp, st + f" Ideal by the second route: {sh['Cf']:.3f} against {n['Cfi']:.3f} here. The cut plug tip is covered only by the assumed nozzle efficiency.")
    item("Gas pressure at the nozzle exit", n["pe"] / 1e5, "bar", "pe/pc = (1+(g-1)/2 M^2)^(-g/(g-1))", S_SUTTON, inp, f"Exit Mach number {n['Me']:.2f}. Below sea-level air pressure, so slightly over-expanded at sea level.")
    item("Total propellant flow", n["md"], "kg/s", "pc At / c*", S_SUTTON, inp, st); item("Methane flow", n["mf"], "kg/s", "total / (1 + ratio)", S_SUTTON, inp, st); item("Oxygen flow", n["mo"], "kg/s", "total x ratio / (1 + ratio)", S_SUTTON, inp, st)
    item("Thrust in vacuum", n["Fv"] / 1e3, "kN", "Cf pc At", S_SUTTON, inp, st + f" Design target {L.F_TARGET/1e3:.0f} kN: {'met' if n['Fv']>=L.F_TARGET else 'NOT met'} by {abs(n['Fv']/L.F_TARGET-1)*100:.0f} %.")
    item("Thrust in vacuum, second route", n["F_mom"] / 1e3, "kN", "eff (mass flow x exit speed + exit pressure x exit area)", S_SUTTON, inp, "Same gas values, different equation: checks the arithmetic, not the physics.")
    item("Thrust at sea level", n["Fs"] / 1e3, "kN", "vacuum thrust - air pressure x exit area", S_SUTTON, inp, "Ordinary bell-nozzle correction. A plug nozzle may lose less, but no credit is taken.")
    item("Specific impulse in vacuum", n["Iv"], "s", "thrust / (flow x g0)", S_SUTTON, inp, st); item("Specific impulse at sea level", n["Is"], "s", "thrust / (flow x g0)", S_SUTTON, inp, st)
    item("What detonation might change", "NOT CLAIMED", "-", "none", S_BENN + "; " + S_SMITH, {}, "In theory a detonation raises pressure as it burns, so the same injection pressure might give more thrust; one paper quotes a possible gain of up to about 10 %. No gain is claimed for this concept and none is in any number here.")
    A = math.pi * (L.RO ** 2 - L.RI ** 2)
    item("Ring area divided by throat area", A / L.A_THROAT, "-", "pi(Ro^2-Ri^2)/At", "src/layout.py", dict(RO=L.RO, RI=L.RI), "Geometry only.")
    return n

# ============================================================ 2. detonation
def cj_ideal(q, g, W, T1):
    """One-gamma ideal gas. H=(g^2-1)q/(2 g R T1); M = sqrt(1+H)+sqrt(H)."""
    R = RU / W; H = (g * g - 1) * q / (2 * g * R * T1); return (math.sqrt(1 + H) + math.sqrt(H)) * math.sqrt(g * R * T1)
@functools.lru_cache(None)
def cj_equil(P1, mr, T1=298.15):
    """Second route: slowest wave that satisfies mass, momentum and energy with products in equilibrium."""
    W1 = (1 + mr) / (1 / M_CH4 + mr / M_O2); v1 = RU * T1 / (W1 * P1); h1 = h_reactants_gas(mr)
    def D(x):
        P2 = x * P1; f = lambda T: (lambda q: q["h"] - h1 - 0.5 * (P2 - P1) * (v1 + 1 / q["rho"]))(equil(T, P2, mr))
        q = equil(brentq(f, 2000, 6500, xtol=1e-3), P2, mr); return v1 * math.sqrt((P2 - P1) / (v1 - 1 / q["rho"])), q
    o = minimize_scalar(lambda x: D(x)[0], bounds=(12, 60), method="bounded", options=dict(xatol=1e-3)); return dict(D=D(o.x)[0], ratio=o.x, T=D(o.x)[1]["T"], W1=W1)
CELL_N = math.log(3.5 / 0.9) / math.log(540 / 101.325)
def cell_mm(P): return 3.5 * (P / 101325.0) ** -CELL_N
def detonation(P1):
    n = nozzle(); mr = L.MR; c = cj_equil(P1, mr); dm = (L.RO + L.RI) * MM; gap = (L.RO - L.RI) * MM; Dw = 0.68 * c["D"]        # middle of the measured 60-75 %
    rho = P1 * c["W1"] / (RU * 298.15); lam = cell_mm(P1) * MM; h1 = n["md"] / (rho * gap * Dw); hmin = 12 * lam
    return dict(P1=P1, D=c["D"], Dw=Dw, f1=c["D"] / (math.pi * dm), fw=Dw / (math.pi * dm), rho=rho, lam=lam, h1=h1, hmin=hmin, gapmin=0.2 * hmin, dmin=7 * hmin / math.pi, nmax=h1 / hmin, nlo=h1 / (17 * lam), nhi=h1 / (7 * lam), dm=dm, gap=gap, pr=c["ratio"])
def detonation_items():
    n = nozzle(); d = detonation(10e5); R = RU / (cj_equil(10e5, L.MR)["W1"]); g = 1.17; q = g * (RU / 20e-3) / (g - 1) * (3400 - 298); D1 = cj_ideal(q, g, cj_equil(10e5, L.MR)["W1"], 298.15)
    inp = dict(oxygen_to_methane=L.MR, fresh_gas_K=298, mean_ring_diameter_mm=L.RO + L.RI, gap_mm=L.RO - L.RI)
    cv = "Assumes well-mixed gases at 298 K. Here the oxygen arrives as a cold liquid and the methane as warm gas, so mixing and evaporation are real unknowns."
    item("Ideal detonation wave speed, textbook relation", D1, "m/s", "D = [sqrt(1+H)+sqrt(H)] sqrt(g R T1), H=(g^2-1)q/(2 g R T1), q = cp (Tc - T1)", S_CJ, dict(inp, gamma=g, q_MJ_per_kg=q / 1e6), "One fixed gamma for burnt and unburnt gas is crude; the second route is the better value. " + cv)
    item("Ideal detonation wave speed, second route", d["D"], "m/s", "slowest wave satisfying mass, momentum and energy with products in equilibrium", S_THERMO, dict(inp, fresh_gas_bar=10), f"Used for the frequencies below. The same solver gives {cj_equil(101325.0, 3.98956)['D']:.0f} m/s for the exact-burn mixture at 1 atmosphere; a published thermodynamic study gives about 2383 m/s (search excerpt, not opened). " + cv)
    for k in range(1, 9):
        item(f"Wave passing frequency, {k} wave{'s' if k>1 else ''}", k * d["f1"] / 1e3, "kHz", "waves x wave speed / (pi x mean diameter)", "Geometry; speed from the item above; measured fraction from " + S_SMITH, dict(inp, waves=k), f"Upper limit at the ideal speed. At the 60 to 75 % of ideal speed reported in tests: {k*.60*d['f1']/1e3:.1f} to {k*.75*d['f1']/1e3:.1f} kHz. The number of waves cannot be chosen or predicted here.")
    rows = [detonation(p * 1e5) for p in (5, 10, 20, 40)]
    item("Detonation cell size for methane and oxygen", "not known at these conditions", "mm", f"3.5 (p / 1 atm)^-{CELL_N:.2f} through two published points", S_CELL, dict(points="3.5 mm at 101 kPa; 0.9 mm at 540 kPa"), "Extrapolation, for exact-burn gas mixtures only: " + ", ".join(f"{r['lam']*1e3:.2f} mm at {r['P1']/1e5:.0f} bar" for r in rows) + ". The 20 and 40 bar values lie beyond any test. No value was found for this mixture ratio with liquid oxygen.")
    item("Fresh gas pressure ahead of the wave", "not known", "bar", "none", S_BYK, {}, "It is lower than the 40 bar mean and must be assumed; 5 to 40 bar is scanned below.")
    item("Fill height available with one wave", [round(r["h1"] * 1e3, 1) for r in rows], "mm at 5, 10, 20, 40 bar fresh gas", "flow / (density x gap x wave speed); divide by the number of waves", "Mass balance; approach of " + S_BYK, dict(inp, flow=n["md"], wave_speed=d["Dw"]), "Wave speed taken as 68 % of ideal. " + cv)
    item("Smallest fill height by the published rule", [round(r["hmin"] * 1e3, 2) for r in rows], "mm at 5, 10, 20, 40 bar fresh gas", "(12 +/- 5) x cell size", S_BYK, inp, "The +/- 5 is the published scatter. Uses the extrapolated cell size.")
    item("Most waves the published fill rule allows", [round(r["nmax"], 1) for r in rows], "waves at 5, 10, 20, 40 bar fresh gas", "fill height with one wave / smallest fill height", S_BYK, inp, "With the published scatter: " + "; ".join(f"{r['nlo']:.1f} to {r['nhi']:.1f} at {r['P1']/1e5:.0f} bar" for r in rows) + ". Below 1 would mean no wave.")
    item("Smallest ring gap by the published rule", [round(r["gapmin"] * 1e3, 2) for r in rows], "mm at 5, 10, 20, 40 bar fresh gas", "0.2 x smallest fill height", S_BYK, dict(inp, gap_here_mm=L.RO - L.RI), f"This ring has {L.RO-L.RI:.0f} mm: satisfied on paper. No maximum gap rule was found. A tested methane/oxygen ring had 5 mm on 76 mm diameter, so ours is wide and the waves may fill it unevenly.")
    item("Smallest ring diameter by the published rule", [round(r["dmin"] * 1e3, 1) for r in rows], "mm at 5, 10, 20, 40 bar fresh gas", "7 x smallest fill height / pi", S_BYK, dict(inp, outer_diameter_mm=2 * L.RO), f"This ring is {2*L.RO:.0f} mm across: satisfied on paper. The factor 7 (scatter about 2) is from memory.")
    ok = all(r["nmax"] >= 1 for r in rows)
    item("Does the ring satisfy the published size rules", "yes on paper, only with an extrapolated cell size" if ok else "NOT at every scanned pressure", "-", "the three rules above", S_BYK, inp, "Honest answer: not known at these conditions. Passing these rules does not show that a detonation would start or keep going.")
    return rows

# ============================================================ 3. cooling
_AS = CP.AbstractState("HEOS", "Methane")
def ch4_hp(h, P): _AS.update(CP.HmassP_INPUTS, h, P); return dict(T=_AS.T(), rho=_AS.rhomass(), mu=_AS.viscosity(), k=_AS.conductivity(), cp=_AS.cpmass(), s=_AS.smass(), a=_AS.speed_sound())
def ch4_h(T, P): return CP.PropsSI("Hmass", "T", T, "P", P, "Methane")
def _resample(line, step=2.0):
    P = np.asarray(line, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(int(s[-1] / step), 2); q = np.linspace(0, s[-1], n + 1); return np.c_[np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], s[-1] / n
def _plug_mach():
    M = np.linspace(1.0 + 1e-6, L.M_EXIT, len(L._P)); return -L._P[::-1, 1], M[::-1]
def bartz(A_ratio, M, Twg, n, Dh):
    """Bartz short form. Dh = 2 x throat gap stands in for the round throat diameter; throat curvature term taken as 1."""
    g = 1.2; T0, W, cp = n["Tc"], n["W"] * 1e3, n["cpf"]; mu = 1.184e-7 * W ** 0.5 * T0 ** 0.6; Pr = 4 * g / (9 * g - 5); f = 1 + (g - 1) / 2 * M * M
    sig = 1 / ((0.5 * Twg / T0 * f + 0.5) ** 0.68 * f ** 0.12); Taw = T0 * (1 + Pr ** (1 / 3) * (g - 1) / 2 * M * M) / f
    return 0.026 / Dh ** 0.2 * (mu ** 0.2 * cp / Pr ** 0.6) * (n["Pc"] / n["cs"]) ** 0.8 * A_ratio ** 0.9 * sig, Taw
@functools.lru_cache(None)
def stations(side):
    """Wall stations in coolant order: outer wall from the lip up to the injector, inner circuit from the plug tip up to the injector."""
    line, other = (L.OUTER_HOT, L.INNER_ALL) if side == "outer" else (L.INNER_ALL, L.OUTER_HOT); P, ds = _resample(line[::-1]); zs, Ms = None, None; out = []; At = L.A_THROAT; g = L.GAMMA_SHAPE
    zP, MP = _plug_mach()
    for a, b in zip(P[:-1], P[1:]):
        r, z = (a + b) / 2
        if side == "inner" and z < L.ZP_T: M = float(np.interp(-z, zP[::-1], MP[::-1])) if zP[0] > zP[-1] else float(np.interp(-z, zP, MP)); x = 1 / area_ratio(max(M, 1.0001), g)
        else:
            s, ro = ring_gap(np.array([r, z]), other); x = min(At / (math.pi * s * (r + ro)), 1.0); M = 1.0 if x > 0.9999 else brentq(lambda m: area_ratio(m, g) - 1 / x, 1e-3, 0.99999)
        out.append((r, z, x, M))
    return out, ds * MM
def march(side, mdot, T_in, P_in, geo=None, qf=1.0, hf=1.0):
    """1-D march with rib fins. geo=(number, width, depth) replaces the layout channels. qf, hf scale the gas and coolant heat transfer."""
    n = nozzle(); st, ds = stations(side); N0, w, H = geo or ((L.N_CH_OUT, L.W_CH_OUT, L.CH_DEPTH) if side == "outer" else (L.N_CH_IN, L.W_CH_IN, L.CH_DEPTH)); w, H = w * MM, H * MM; tw = L.T_HOT * MM
    h, P, Q, rows, Tw = ch4_h(T_in, P_in), P_in, 0.0, [], 700.0; Dg = 2 * L.G_T * MM; sgn = 1 if side == "outer" else -1; h0 = h; f_old = None
    for r, z, x, M in st:
        rc = (r + sgn * (L.T_HOT + H * 1e3 / 2)) * MM; N = N0
        while 2 * math.pi * rc / N < w + 0.8 * MM and N > 4: N = N // 2                      # the layout lets the plug owner halve the number where the ring is small
        pitch = 2 * math.pi * rc / N; rib = pitch - w; A = w * H * N; Dh = 2 * w * H / (w + H); c = ch4_hp(h, P); v = mdot / (c["rho"] * A); Re = c["rho"] * v * Dh / c["mu"]; Pr = c["cp"] * c["mu"] / c["k"]
        f = (-1.8 * math.log10((ROUGH / Dh / 3.7) ** 1.11 + 6.9 / Re)) ** -2; fs = (0.79 * math.log(Re) - 1.64) ** -2
        hc = hf * (fs / 8) * (Re - 1000) * Pr / (1 + 12.7 * math.sqrt(fs / 8) * (Pr ** (2 / 3) - 1)) * c["k"] / Dh; mm = math.sqrt(2 * hc / (K_CU * rib)); eta = math.tanh(mm * H) / (mm * H)
        area = (w + 2 * eta * H) * N / (2 * math.pi * r * MM)
        for _ in range(60):
            hg, Taw = bartz(x, M, Tw, n, Dg); hg *= qf; q = (Taw - c["T"]) / (1 / hg + tw / K_CU + 1 / (hc * area)); T2 = Taw - q / hg
            if abs(T2 - Tw) < 0.05: break
            Tw = 0.5 * (Tw + T2)
        dQ = q * 2 * math.pi * r * MM * ds; dpf = f * ds / Dh * 0.5 * c["rho"] * v * v; G2 = (mdot / A) ** 2; dpa = 0.0 if f_old is None else (mdot / A) * (v - f_old); f_old = v
        rows.append(dict(z=z, r=r, q=q, Tw=T2, Tc=T2 - q * tw / K_CU, Tb=c["T"], v=v, hg=hg, hc=hc, N=N, Ma=v / c["a"], P=P, Pr=Pr, Taw=Taw)); h += dQ / mdot; P -= dpf + max(dpa, 0); Q += dQ
        if P < 47e5: raise ValueError("coolant pressure fell too low")
    e = ch4_hp(h, P); i = max(range(len(rows)), key=lambda k: rows[k]["Tw"])
    return dict(rows=rows, Q=Q, dp=P_in - P, h=h, T=e["T"], P=P, rho=e["rho"], v=[min(r["v"] for r in rows), max(r["v"] for r in rows)], hot=rows[i], qmax=max(r["q"] for r in rows), qmean=Q / sum(2 * math.pi * r["r"] * MM * ds for r in rows), h_in=h0, mdot=mdot, a=e["a"])
def area_mm(d): return math.pi * d * d / 4 * 1e-6
def cooling(T_in, P_in, geo_o=None, geo_i=None, qf=1.0, hf=1.0):
    """Two parallel circuits fed from one pump: the split is the one that gives both the same pressure loss, ports included."""
    m = nozzle()["mf"]; rho_in = CP.PropsSI("Dmass", "T", T_in, "P", P_in, "Methane")
    def one(side, md):
        a, b = ("J_O_IN", "J_O_OUT") if side == "outer" else ("J_I_IN", "J_I_OUT"); vi = md / (rho_in * area_mm(L.PORTS[a]["bore"])); d1 = 1.5 * 0.5 * rho_in * vi ** 2      # one manifold turn plus channel entry
        c = march(side, md, T_in, P_in - d1, geo_o if side == "outer" else geo_i, qf, hf); vo = md / (c["rho"] * area_mm(L.PORTS[b]["bore"])); d2 = 1.5 * 0.5 * c["rho"] * vo ** 2; c.update(dp_port=d1 + d2, dp_all=c["dp"] + d1 + d2, vi=vi, vo=vo); return c
    f = lambda x: one("outer", x * m)["dp_all"] - one("inner", (1 - x) * m)["dp_all"]; prev = None
    for x in np.arange(0.20, 0.86, 0.05):                                                 # outside some range one side boils dry or runs out of pressure: skip those points
        try: y = f(x)
        except ValueError: continue
        if prev and prev[1] < 0 <= y: x = brentq(f, prev[0], x, xtol=1e-3); break
        prev = (x, y)
    else: raise ValueError("no split gives equal pressure loss")
    o, i = one("outer", x * m), one("inner", (1 - x) * m); P = P_in - max(o["dp_all"], i["dp_all"]); h = x * o["h"] + (1 - x) * i["h"]; e = ch4_hp(h, P)
    return dict(o=o, i=i, split=x, P=P, h=h, T=e["T"], Q=o["Q"] + i["Q"], P_in=P_in, T_in=T_in, h_in=ch4_h(T_in, P_in))

# ============================================================ 4. power balance
def pump(fluid, md, T, P1, P2, eta):
    r = CP.PropsSI("Dmass", "T", T, "P", P1, fluid); h1 = CP.PropsSI("Hmass", "T", T, "P", P1, fluid); s1 = CP.PropsSI("Smass", "T", T, "P", P1, fluid); w = (P2 - P1) / r / eta; h2 = h1 + w
    return dict(rho=r, W=md * w, W2=md * (CP.PropsSI("Hmass", "P", P2, "Smass", s1, fluid) - h1) / eta, h=h2, T=CP.PropsSI("T", "Hmass", h2, "P", P2, fluid), Q=md / r, dh=(P2 - P1) / r, pv=CP.PropsSI("P", "T", T, "Q", 0, fluid), P1=P1, P2=P2)
def turbine_exit(h1, P1, w, eta):
    """Exit pressure of a turbine that gives w J/kg. None if the methane cannot give that much."""
    s = ch4_hp(h1, P1)["s"]; hs = h1 - w / eta; lo = CP.PropsSI("Hmass", "P", 12e5, "Smass", s, "Methane")
    if hs < lo: return None
    return brentq(lambda P: CP.PropsSI("Hmass", "P", P, "Smass", s, "Methane") - hs, 12e5, P1, xtol=10)
def cycle(Pd, Q_over=None, **kw):
    """One pass round the engine for a chosen methane pump outlet pressure. spare = pressure left over at the injector."""
    n = nozzle(); Pinj = n["Pc"] * (1 + DP_INJ); fp = pump("Methane", n["mf"], T_F, P_TANK, Pd, ETA_PF); op = pump("Oxygen", n["mo"], T_O, P_TANK, Pinj + 5e5, ETA_PO)      # 5 bar for the oxygen valve and line
    vv = n["mf"] / (fp["rho"] * area_mm(L.PORTS["MFV_IN"]["bore"])); c = cooling(fp["T"], Pd - 3.0 * 0.5 * fp["rho"] * vv ** 2, **kw)                                              # valve and line: 3 velocity heads
    mt = n["mf"] * (1 - BYPASS); w1, w2 = fp["W"] / ETA_M / mt, op["W"] / ETA_M / mt; P1 = c["P"] - 1e5; Pa = turbine_exit(c["h"], P1, w1, ETA_T); out = dict(fp=fp, op=op, c=c, Pd=Pd, Pinj=Pinj, P1=P1, w1=w1, w2=w2, mt=mt, ok=False, spare=-1e7)
    if Pa is None or Pa < 47e5: return out                                              # below the critical pressure it could not feed the 48 bar injector anyway
    Pb = turbine_exit(c["h"] - w1, Pa - 1e5, w2, ETA_T)
    if Pb is None: return out
    h3 = c["h"] - w1 - w2; hm = (1 - BYPASS) * h3 + BYPASS * c["h"]; e = ch4_hp(h3, Pb); out.update(Pa=Pa, Pb=Pb, spare=Pb - 1e5 - Pinj, ok=Pb - 1e5 >= Pinj, T2=ch4_hp(c["h"] - w1, Pa)["T"], T3=e["T"], hm=hm); return out
def close_cycle(**kw):
    """Lowest methane pump outlet pressure at which the loop closes, scanning 60 to 260 bar. None if it never does."""
    last = None; best = None
    for p in range(65, 265, 10):
        try: c = cycle(p * 1e5, **kw)
        except ValueError: continue
        if best is None or c["spare"] > best["spare"]: best = c
        if c["ok"]:
            if last is None: return c, best
            p0 = brentq(lambda x: cycle(x, **kw)["spare"], last * 1e5, p * 1e5, xtol=2e4); r = cycle(p0 + 3e4, **kw); return r, r
        last = p
    return None, best
def shaft(dh, Q, D, stages):
    u = math.sqrt(dh / stages / PSI); w = 2 * u / D; ds = dh / stages; return dict(u=u, w=w, rpm=w * 30 / math.pi, ns=w * math.sqrt(Q) / ds ** 0.75, b2=Q / (math.pi * D * 0.10 * u))

# ============================================================ output
ALT_O, ALT_I = (220, 1.2, 1.2), (180, 1.2, 2.4)       # comparison only: channels an owner could still draw (1.2 mm is the smallest gap the leak test sees)
def cooling_items(cy, label, geo_o, geo_i):
    c = cy["c"]; inp = dict(methane_flow=nozzle()["mf"], inlet_K=c["T_in"], inlet_bar=c["P_in"] / 1e5, outer_channels=geo_o, inner_channels=geo_i, wall_mm=L.T_HOT, k_wall=K_CU, roughness_um=ROUGH * 1e6, share_to_outer=c["split"])
    cv = "Bartz was made for round, steady rocket throats; here twice the ring gap stands in for the diameter. Scatter of 20 to 30 % is normal even where it fits, and a detonation is not steady. Fixed wall conductivity; methane near its critical point can cool worse than this formula says."
    for k, nm in (("o", "outer wall"), ("i", "plug and inner wall")):
        s = c[k]; t = s["hot"]; bad = t["Tw"] > T_WALL_MAX
        item(f"Hottest wall temperature, {nm}{label}", t["Tw"], "K", "wall = gas - q / hg; q = (gas - methane) / (1/hg + t/k + 1/(hc x area ratio))", S_BARTZ + "; " + S_GNI, inp, (("WOULD MELT: copper melts near 1350 K. " if t["Tw"] > 1350 else f"TOO HOT: above the {T_WALL_MAX:.0f} K ceiling used here for copper alloy. ") if bad else f"Below the {T_WALL_MAX:.0f} K ceiling used here. ") + f"At z = {t['z']:.0f} mm, methane-side face {t['Tc']:.0f} K. " + cv)
        item(f"Heat into the {nm}{label}", s["Q"] / 1e3, "kW", "sum of q x wall area", S_BARTZ, inp, cv); item(f"Highest heat flux, {nm}{label}", s["qmax"] / 1e6, "MW/m2", "as above", S_BARTZ, inp, f"Mean {s['qmean']/1e6:.1f} MW/m2. Published detonation calorimeter values: 5 to 18 MW/m2, at conditions other than ours. " + cv)
        item(f"Methane speed in the channels, {nm}{label}", [round(float(x), 1) for x in s["v"]], "m/s, lowest and highest", "flow / (density x channel area)", "Continuity; " + S_CP, inp, "VERY SLOW at the cold end: rocket throats usually need some tens of m/s." if s["v"][0] < 10 else "In the usual range of roughly 10 to 100 m/s.")
        item(f"Pressure loss, {nm}{label}", s["dp_all"] / 1e5, "bar", "friction f L/D rho v^2/2 + acceleration + 1.5 velocity heads at each port", S_GNI, inp, f"Channels {s['dp']/1e5:.2f} bar, ports and manifolds {s['dp_port']/1e5:.2f} bar. Loss factors assumed.")
        item(f"Methane temperature leaving the {nm}{label}", s["T"], "K", "enthalpy in + heat / flow", S_CP, inp, "Follows the heat estimate, so it is as uncertain as Bartz." + (" Above 625 K, the upper limit of the methane property data, so extrapolated." if s["T"] > 625 else ""))
    item(f"Methane temperature at the turbine{label}", c["T"], "K", "mixed enthalpy of both circuits", S_CP, inp, f"Total heat {c['Q']/1e3:.0f} kW; {c['split']*100:.0f} % of the methane takes the outer wall because both paths lose the same pressure.")
def cycle_items(cy, label):
    n = nozzle(); f, o = cy["fp"], cy["op"]; sf, so = shaft(f["dh"], f["Q"], D_FP, N_FP), shaft(o["dh"], o["Q"], D_OP, 1); inp = dict(pump_efficiency_methane=ETA_PF, pump_efficiency_oxygen=ETA_PO, turbine_efficiency=ETA_T, mechanical=ETA_M, tank_bar=P_TANK / 1e5, injector_drop=DP_INJ, bypass=BYPASS)
    cv = "Efficiencies are guesses typical of small machines; nothing here comes from a pump map."
    item(f"Methane pump outlet pressure needed{label}", f["P2"] / 1e5, "bar", "lowest pressure at which turbine work = pump work", S_PUMP, inp, cv); item(f"Oxygen pump outlet pressure{label}", o["P2"] / 1e5, "bar", "injector pressure + 5 bar", S_PUMP, inp, cv)
    item(f"Methane pump power{label}", f["W"] / 1e3, "kW", "flow x pressure rise / (density x efficiency)", S_PUMP, inp, f"Second route by enthalpy: {f['W2']/1e3:.1f} kW. For scale, " + S_EXP); item(f"Oxygen pump power{label}", o["W"] / 1e3, "kW", "flow x pressure rise / (density x efficiency)", S_PUMP, inp, f"Second route by enthalpy: {o['W2']/1e3:.1f} kW.")
    item(f"Turbine pressures{label}", [round(float(x) / 1e5, 1) for x in (cy["P1"], cy["Pa"], cy["Pb"])], "bar: in, between, out", "isentropic expansion x efficiency, real methane", S_CP, inp, f"Overall pressure ratio {cy['P1']/cy['Pb']:.2f}. Exit must stay above {cy['Pinj']/1e5+1:.0f} bar to feed the injector."); item(f"Turbine temperatures{label}", [round(x) for x in (cy["c"]["T"], cy["T2"], cy["T3"])], "K: in, between, out", "energy balance", S_CP, inp, "Warm gas only; nothing on the turbine side runs hot.")
    for nm, s, D, st in (("Methane", sf, D_FP, 2), ("Oxygen", so, D_OP, 1)):
        item(f"{nm} pump shaft speed{label}", round(s["rpm"], -2), "rev/min", "tip speed = sqrt(head work per stage / 0.5)", S_PUMP, dict(diameter_mm=D * 1e3, stages=st, head_coefficient=PSI), "Set by the impeller size in the brief. Bearing and shaft vibration limits not checked."); item(f"{nm} impeller tip speed{label}", s["u"], "m/s", "as above", S_PUMP, dict(diameter_mm=D * 1e3), "Modest: high-strength impellers run at several hundred m/s.")
        item(f"{nm} pump specific speed{label}", s["ns"], "- (radians)", "w sqrt(Q) / (work per stage)^0.75", S_PUMP, {}, f"{s['ns']*2733:.0f} in US units. " + ("Low: narrow passages and poor efficiency. " if s["ns"] < 0.35 else "Within the radial-pump range. ") + f"Impeller outlet width comes out near {s['b2']*1e3:.1f} mm.")
        p = f if nm == "Methane" else o; nss = s["w"] * math.sqrt(p["Q"]) / ((P_TANK - p["pv"]) / p["rho"]) ** 0.75
        item(f"{nm} pump suction specific speed{label}", nss, "- (radians)", "w sqrt(Q) / (inlet pressure margin / density)^0.75", S_PUMP, dict(inlet_bar=P_TANK / 1e5, vapour_bar=p["pv"] / 1e5), f"{nss*2733:.0f} in US units; an inducer is needed above roughly 3. The 3 bar inlet pressure is assumed.")
        w = cy["w1"] if nm == "Methane" else cy["w2"]; item(f"{nm} turbine blade speed over jet speed{label}", s["w"] * D_T / 2 / math.sqrt(2 * w / ETA_T), "-", "U / sqrt(2 x ideal work)", S_PUMP, dict(mean_diameter_mm=D_T * 1e3), "Best efficiency for a single stage is usually near 0.4 to 0.6. The 80 mm turbine diameter is assumed.")
def port_items(cy):
    c, n = cy["c"], nozzle(); mf, mo = n["mf"], n["mo"]; mt = cy["mt"]; D = lambda h, P: ch4_hp(h, P); rf, ro = cy["fp"]["rho"], cy["op"]["rho"]; cold = D(cy["fp"]["h"], cy["Pd"]); hot = D(c["h"], c["P"]); mid = D(c["h"] - cy["w1"], cy["Pa"]); out = D(c["h"] - cy["w1"] - cy["w2"], cy["Pb"])
    rO2 = CP.PropsSI("Dmass", "Hmass", cy["op"]["h"], "P", cy["op"]["P2"], "Oxygen"); eo, ei = D(c["o"]["h"], c["o"]["P"]), D(c["i"]["h"], c["i"]["P"]); liq = lambda m, r: (m, r, None); gas = lambda m, e: (m, e["rho"], e["a"]); F, I = {}, None
    for k in ("FP_IN", "F_TANK"): F[k] = liq(mf, rf)
    for k in ("OP_IN", "OX_TANK"): F[k] = liq(mo, ro)
    for k in ("OP_OUT", "MOV_IN", "MOV_OUT", "INJ_OX_IN"): F[k] = liq(mo, rO2)
    for k in ("FP_OUT", "MFV_IN", "MFV_OUT"): F[k] = liq(mf, cold["rho"])
    F.update(J_O_IN=liq(c["o"]["mdot"], cold["rho"]), J_I_IN=liq(c["i"]["mdot"], cold["rho"]), J_O_OUT=gas(c["o"]["mdot"], eo), J_I_OUT=gas(c["i"]["mdot"], ei), FT_IN=gas(mt, hot), FT_OUT=gas(mt, mid), OT_IN=gas(mt, mid), OT_OUT=gas(mt, out), INJ_F_IN=gas(mt, out), TBV_IN=gas(mf - mt, hot), TBV_OUT=gas(mf - mt, hot), INJ_F_BYP=gas(mf - mt, D(c["h"], cy["Pb"])))
    bad = []; res = {}
    for k, p in L.PORTS.items():
        m, r, a = F[k]; v = m / (r * area_mm(p["bore"])); lo, hi = ((1, 6) if k in ("FP_IN", "OP_IN", "F_TANK", "OX_TANK") else (3, 15)) if a is None else (10, 0.3 * a); flag = "usual range" if lo <= v <= hi else ("LOW: bore larger than needed" if v < lo else "HIGH: bore small"); res[k] = v
        if flag != "usual range": bad.append(f"{k} {v:.1f} m/s ({flag})")
        item(f"Flow speed at port {k}", v, "m/s", "flow / (density x bore area)", S_PIPE + "; " + S_CP, dict(bore_mm=p["bore"], flow=m, density=r), f"{flag} ({lo:.0f} to {hi:.0f} m/s used here)." + (f" Mach {v/a:.2f}." if a else ""))
    item("Ports outside the usual speed range", bad or "none", "-", "list of the flags above", S_PIPE, {}, "Uses the methane densities of the comparison channels, because the drawn channels do not give a usable balance." if cy.get("alt") else "Uses the balance with the drawn channels."); return res
MODULES = ["chamber", "plug", "injector", "tp_fuel", "tp_lox", "valves", "lines", "structure", "harness"]      # by name, so scratch files in the store are not counted
def mass_items():
    try:
        sys.path.insert(0, f"{ROOT}/tools"); import buildmod; P, _ = buildmod.load(MODULES)
    except Exception as e: P = []
    if not P: item("Mass of the modelled parts", "not available yet", "kg", "sum of volume x density", "out/_cache", {}, "No parts were stored when this ran; run src/calcs.py again after the build."); return None
    by = {}
    for p in P: by[p["module"]] = by.get(p["module"], 0) + p["volume"] * 1e-9 * MATERIALS[p["material"]][0]
    t = sum(by.values()); item("Mass of the modelled parts", t, "kg", "sum of volume x density", "out/_cache; densities in common.MATERIALS", {k: round(v, 2) for k, v in by.items()}, f"{len(P)} display parts from modules {', '.join(sorted(by))}. " + ("NOT the whole engine yet: run again when every module is stored. " if len(by) < len(MODULES) else "") + "Not a flight weight.")
    if len(by) == len(MODULES): item("Vacuum thrust over weight of the modelled parts", nozzle()["Fv"] / (t * G0), "-", "thrust / (mass x g0)", "thrust item and mass item", {}, "Display parts only; never a flight figure."); return t

@functools.lru_cache(None)
def solve():
    drawn, best_d = close_cycle(); alt, best_a = close_cycle(geo_o=ALT_O, geo_i=ALT_I)
    if alt: alt["alt"] = drawn is None
    return drawn, best_d, alt, best_a
def run(write=True):
    ITEMS.clear(); n = nozzle_items(); det = detonation_items(); drawn, best_d, alt, best_a = solve(); lay_o, lay_i = (L.N_CH_OUT, L.W_CH_OUT, L.CH_DEPTH), (L.N_CH_IN, L.W_CH_IN, L.CH_DEPTH)
    main = drawn or best_d; cooling_items(main, "", lay_o, lay_i)
    hot = max(main["c"][k]["hot"]["Tw"] for k in "oi"); item("Do the drawn channels keep the walls cool enough", "NO" if hot > T_WALL_MAX else "yes on paper", "-", "hottest wall against the ceiling", S_BARTZ, dict(ceiling_K=T_WALL_MAX, hottest_K=round(hot)), "The drawn channels have too much flow area, so the methane moves slowly and takes up heat poorly." if hot > T_WALL_MAX else "Margin smaller than the uncertainty of the method.")
    P0, T0 = main["c"]["P_in"], main["c"]["T_in"]; sens = {}
    for nm, q, h in (("50 % more gas-side heat transfer", 1.5, 1.0), ("30 % less methane-side heat transfer", 1.0, 0.7)):
        for lab, a, b in (("drawn", None, None), ("comparison", ALT_O, ALT_I)):
            try: s = cooling(T0, P0, a, b, q, h); sens[f"{nm}, {lab} channels"] = [round(s[k]["hot"]["Tw"]) for k in "oi"]
            except ValueError: sens[f"{nm}, {lab} channels"] = "no answer: methane pressure runs out in the channels"
    item("Hottest walls if the estimate is wrong", sens, "K: outer, inner", "same method with one factor changed", S_NASAHOT, dict(pressure_bar=P0 / 1e5), "Tests disagree on whether detonation chambers run hotter: one paper matched constant-pressure theory, a calorimeter design paper expected clearly more. 50 % more is a what-if, not a prediction.")
    need = {}
    for lab, a, b in (("drawn channels", None, None), ("comparison channels", ALT_O, ALT_I)):
        for k, nm in (("o", "outer"), ("i", "inner")):
            f = lambda q: cooling(T0, P0, a, b, q, 1.0)[k]["hot"]["Tw"] - T_WALL_MAX
            need[f"{nm} wall, {lab}"] = round(brentq(f, 0.05, 1.0, xtol=5e-3), 2) if f(1.0) > 0 else 1.0
    item("Share of the textbook gas-side heat transfer the walls could stand", need, "fraction of the Bartz value", "found so that the hottest wall is at the ceiling", S_BARTZ, dict(ceiling_K=T_WALL_MAX, pressure_bar=P0 / 1e5), "The rest would have to be removed by something this concept does not have: a film of cooler gas, an insulating coating, or a wider throat at lower chamber pressure. Lower pressure alone helps little, because the methane flow falls with it.")
    item("Reach of the outer cooling ring manifolds", [L.JI_TORUS["z"], L.JO_TORUS["z"]], "mm above the lip: cold ring, warm ring", "src/layout.py", "src/layout.py", dict(injector_face_mm=L.Z_FACE), f"The heat estimate assumes channels from the very lip up to the injector face. The manifolds sit at {L.JI_TORUS['z']:.0f} and {L.JO_TORUS['z']:.0f} mm, so the channels must double back at both ends. Otherwise the lip and the top {L.Z_FACE-L.JO_TORUS['z']:.0f} mm, where the detonation runs, have no cooling.")
    if alt: cooling_items(alt, " (comparison: smaller channels)", ALT_O, ALT_I)
    item("Does the closed expander power balance close with the drawn channels", "yes on paper" if drawn else "NO", "-", "turbine work = pump work with the injector still fed", S_PUMP, dict(scan_bar="65 to 255"), (f"Closes at {drawn['Pd']/1e5:.0f} bar methane pump outlet with {BYPASS*100:.0f} % bypass. But it relies on wall temperatures that are {'NOT acceptable' if hot>T_WALL_MAX else 'acceptable on paper'}." if drawn else f"Best case still misses by {-best_d['spare']/1e5:.0f} bar."))
    item("Does it close with the smaller comparison channels", "yes on paper" if alt else "NO", "-", "same", S_PUMP, dict(outer=ALT_O, inner=ALT_I), f"Closes at {alt['Pd']/1e5:.0f} bar methane pump outlet." if alt else f"Misses by {-best_a['spare']/1e5:.0f} bar.")
    for lab, a, b, nm in (("drawn", None, None, "drawn channels"), ("smaller comparison", ALT_O, ALT_I, "comparison channels")):
        qw = min(need[f"outer wall, {nm}"], need[f"inner wall, {nm}"])
        def best(q):
            v = []
            for p in (95e5, 135e5, 175e5, 235e5):
                try: v.append(cycle(p, geo_o=a, geo_i=b, qf=q)["spare"])
                except ValueError: pass
            return max(v, default=-1e7)
        qc = next((q for q in np.arange(1.0, 0.2, -0.05) if best(q) < 0), None); qc = 1.0 if qc is None else min(qc + 0.05, 1.0); sp = best(qw)
        item(f"Cool walls and a closed power balance together, {lab} channels", "NO" if qw < qc else "yes on paper", "-", "heat the turbines need against heat the walls can stand", S_BARTZ + "; " + S_PUMP, dict(walls_can_stand=qw, balance_needs_at_least=round(float(qc), 2)),
             f"THE MAIN CONFLICT OF THIS CONCEPT. The turbines need about {qc*100:.0f} % or more of the textbook heat, but the walls survive only about {qw*100:.0f} % of it. At that lower heat " + ("the turbines cannot reach the injector pressure at any pump outlet pressure tried (95 to 235 bar)." if sp < 0 else "it still closes."))
    x = march("inner", n["mf"], T0, 140e5, (308, 1.0, 1.6)); item("Hottest inner wall if ALL the methane went through very fine inner channels", x["hot"]["Tw"], "K", "same method", S_BARTZ + "; " + S_GNI, dict(channels=(308, 1.0, 1.6), inlet_bar=140), f"Pressure loss {x['dp']/1e5:.0f} bar. Limiting case only. Channel changes alone do not bring the throat below {T_WALL_MAX:.0f} K.")
    use = drawn or alt
    if use:
        cycle_items(use, "" if drawn else " (comparison: smaller channels)")
        kw = {} if drawn else dict(geo_o=ALT_O, geo_i=ALT_I); hd = cycle(use["Pd"] * 1.15, **kw); item("Turbine work margin", BYPASS * 100, "%", "methane sent round the turbines at the balance point", S_PUMP, dict(bypass=BYPASS), f"By choice: the balance point is defined with {BYPASS*100:.0f} % bypassed. Raising the pump outlet by 15 % leaves {hd['spare']/1e5:.1f} bar spare at the injector, so there is {'some' if hd['spare']>0 else 'NO'} room.")
        g = globals(); keep = (ETA_PF, ETA_PO, ETA_T)
        try: g["ETA_PF"], g["ETA_PO"], g["ETA_T"] = (x - 0.10 for x in keep); w, b = close_cycle(**kw)
        finally: g["ETA_PF"], g["ETA_PO"], g["ETA_T"] = keep
        item("Pump outlet pressure needed if every efficiency is 10 points lower", w["Pd"] / 1e5 if w else "does not close", "bar", "same balance", S_PUMP, dict(efficiencies=[round(x - .1, 2) for x in keep]), f"Against {use['Pd']/1e5:.0f} bar at the assumed efficiencies." if w else "The closed balance depends on efficiencies nobody has shown for this machine."); port_items(use)
    mass_items()
    if write:
        os.makedirs(f"{ROOT}/checks", exist_ok=True); json.dump(ITEMS, open(f"{ROOT}/checks/calcs.json", "w"), indent=1, default=float)
    _LAST.update(items=list(ITEMS), nozzle=n, detonation=det, drawn=drawn, best_drawn=best_d, alt=alt); return dict(_LAST)

# ============================================================ tests
class T(unittest.TestCase):
    def test_gas_data_against_coolprop(self):
        for k, f in dict(H2="Hydrogen", O2="Oxygen", H2O="Water", CO="CarbonMonoxide", CO2="CarbonDioxide").items():
            a = _cp(1500.0)[list(_SP).index(k)] * RU; self.assertAlmostEqual(a / CP.PropsSI("Cp0molar", "T", 1500, "P", 1e5, f), 1, delta=0.01)
    def test_equilibrium_conserves_elements(self):
        q = equil(3400, 40e5, 3.0); b = _E.T @ q["y"]; self.assertAlmostEqual(b[1] / b[0], 4, places=6); self.assertAlmostEqual(b[2] / b[0], 6 * M_CH4 / M_O2, places=6); self.assertAlmostEqual(q["y"].sum(), 1, places=9)
    def test_known_flame_and_wave_speed(self):
        self.assertAlmostEqual(at_h(h_reactants_gas(3.98956), 101325.0, 3.98956)["T"], 3050, delta=40)          # usual handbook value for methane in oxygen
        self.assertAlmostEqual(cj_equil(101325.0, 3.98956)["D"], 2383, delta=40)                              # published figure seen in search
    def test_table_values_agree_with_equilibrium(self):
        n = nozzle(); c = n["sh"]["c"]; self.assertLess(abs(c["T"] / n["Tc"] - 1), 0.03); self.assertLess(abs(c["W"] / n["W"] - 1), 0.04); self.assertLess(abs(n["sh"]["cstar"] / n["cs_id"] - 1), 0.03); self.assertLess(abs(n["sh"]["Cf"] / n["Cfi"] - 1), 0.03)
    def test_thrust_two_ways(self): n = nozzle(); self.assertAlmostEqual(n["F_mom"] / n["Fv"], 1, delta=1e-6)
    def test_throat_from_drawn_lines(self): g, r = ring_gap(np.array([L.R_LIP, 0.0]), L.INNER_ALL); self.assertAlmostEqual(math.pi * g * (L.R_LIP + r) / L.A_THROAT, 1, delta=0.01)
    def test_cj_limits(self):
        self.assertAlmostEqual(cj_ideal(0, 1.2, 0.0256, 298.15), math.sqrt(1.2 * RU / 0.0256 * 298.15), places=6)      # no heat: a sound wave
        q = 5e7; self.assertAlmostEqual(cj_ideal(q, 1.2, 0.0256, 298.15) / math.sqrt(2 * 0.44 * q), 1, delta=0.01)    # strong-wave limit
    def test_coolant_energy(self):
        c = (solve()[0] or solve()[1])["c"]; m = nozzle()["mf"]; self.assertAlmostEqual(m * (c["h"] - c["h_in"]) / c["Q"], 1, delta=0.01)
    def test_heat_goes_through_each_layer(self):
        for r in (solve()[0] or solve()[1])["c"]["o"]["rows"]: self.assertAlmostEqual(r["hg"] * (r["Taw"] - r["Tw"]) / r["q"], 1, delta=0.01); self.assertGreater(r["Tw"], r["Tc"]); self.assertGreater(r["Tc"], r["Tb"])
    def test_whole_loop_energy(self):
        for c in (solve()[0], solve()[2]):
            if c: m = nozzle()["mf"]; self.assertAlmostEqual((ch4_h(T_F, P_TANK) * m + c["fp"]["W"] + c["c"]["Q"] - (c["fp"]["W"] + c["op"]["W"]) / ETA_M) / (m * c["hm"]), 1, delta=0.01)
    def test_pump_power_two_ways(self):
        c = solve()[0] or solve()[1]
        for k in ("fp", "op"): self.assertAlmostEqual(c[k]["W2"] / c[k]["W"], 1, delta=0.03)
    def test_items_complete(self):
        r = (_LAST or run(write=False))["items"]; self.assertEqual(len({i["name"] for i in r}), len(r))
        for i in r: self.assertEqual(set(i), {"name", "value", "units", "formula", "source", "inputs", "status", "caveat"}); self.assertEqual(i["status"], STATUS); json.dumps(i, default=float)

if __name__ == "__main__":
    r = run()
    for i in r["items"]: print(f"{i['name']:<74} {str(i['value'])[:90]:>14} {i['units']}")
    t = unittest.main(argv=["calcs"], exit=False).result
    log_event("estimates", "calcs", "ran src/calcs.py and wrote checks/calcs.json", f"{len(r['items'])} items; unit tests {t.testsRun} run, {len(t.failures)} failed, {len(t.errors)} errors"); sys.exit(0 if t.wasSuccessful() else 1)
