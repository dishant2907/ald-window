"""Physical constants and the small set of physics models used everywhere.

Units: SI unless the name says otherwise (T_C in Celsius, GPC in Angstrom/cycle)."""
import numpy as np

KB = 1.380649e-23          # J/K
NA = 6.02214076e23         # 1/mol
R = 8.314                  # J/mol/K
TORR = 133.322             # Pa
M_TMA = 72.09e-3           # kg/mol (monomer)
M_H2O = 18.015e-3

# Reactive surface sites per cycle. Derived from ~1.1 A/cycle Al2O3 at ~3.0 g/cm^3:
# 1.1e-8 cm * 3.0 g/cm^3 / 101.96 g/mol * 2 Al * NA = 3.9e14 Al/cm^2.
N0 = 3.9e14 * 1e4          # sites per m^2


def molecule_mass(M):
    return M / NA


def hk_flux(p_pa, T_K, M=M_TMA):
    """Hertz-Knudsen impingement flux (molecules m^-2 s^-1)."""
    return p_pa / np.sqrt(2 * np.pi * molecule_mass(M) * KB * T_K)


def mean_speed(T_K, M=M_TMA):
    return np.sqrt(8 * KB * T_K / (np.pi * molecule_mass(M)))


def sticking(T_C, s_ref=5e-3, Ea=8e3, T_ref_C=200.0):
    """Initial reaction probability of TMA on an -OH site (weakly activated)."""
    T, Tr = T_C + 273.15, T_ref_C + 273.15
    return s_ref * np.exp(-Ea / R * (1 / T - 1 / Tr))


def gpc_saturated(T_C):
    """Saturated growth per cycle (A/cycle). Phenomenological: falls with temperature as
    the surface loses -OH groups (dehydroxylation). Matches the published trend for
    TMA/H2O (~1.1-1.2 A/cycle near 150-200 C, lower at 300 C)."""
    return np.clip(1.30 - 0.0020 * (np.asarray(T_C) - 100.0), 0.5, 1.5)


def tma_decomposition(T_C, exposure_s, p_ratio=1.0):
    """Extra CVD-like growth (A) from TMA self-decomposition at high temperature.
    ~0.02 A per second of exposure at 300 C, rising steeply (Ea ~ 150 kJ/mol), so it
    matters only near the top of the window."""
    T = np.asarray(T_C) + 273.15
    return 0.02 * np.exp(-150e3 / R * (1 / T - 1 / 573.15)) * exposure_s * p_ratio


def h2o_desorption_tau(T_C, tau_ref=0.3, Ed=40e3, T_ref_C=200.0):
    """Time constant (s) for physisorbed water to leave the surface. Water is 'sticky' at
    low temperature, so it needs much longer purges there."""
    T, Tr = T_C + 273.15, T_ref_C + 273.15
    return tau_ref * np.exp(Ed / R * (1 / T - 1 / Tr))
