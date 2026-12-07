"""Li+ diffusion coefficient from cyclic voltammetry (Randles-Sevcik).

At 25 C:  i_p = 2.69e5 * n^1.5 * A * C * D^0.5 * v^0.5
    i_p  peak current (A)
    n    electrons transferred
    A    electrode area (cm^2)
    C    Li+ concentration (mol cm^-3)
    v    scan rate (V s^-1)
"""

import math

import numpy as np

F = 96485.332
R = 8.314462


def randles_sevcik_constant(n=1, temperature_k=298.15):
    """0.4463 * n^1.5 * F^1.5 / (R T)^0.5 (about 2.69e5 for n=1 at 25 C)."""
    return 0.4463 * n ** 1.5 * F ** 1.5 / math.sqrt(R * temperature_k)


def peak_slope(scan_rates_v_s, peak_currents_a):
    """Least-squares slope of i_p vs v^0.5 (A s^0.5 V^-0.5), intercept left free."""
    x = np.sqrt(np.asarray(scan_rates_v_s, dtype=float))
    y = np.asarray(peak_currents_a, dtype=float)
    if x.size < 2:
        raise ValueError("need at least two scan rates")
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def diffusion_coefficient(slope, area_cm2, concentration_mol_cm3, n=1, temperature_k=298.15):
    """D (cm^2 s^-1) from the slope of i_p vs v^0.5."""
    k = randles_sevcik_constant(n, temperature_k)
    if area_cm2 <= 0 or concentration_mol_cm3 <= 0:
        raise ValueError("area and concentration must be positive")
    return (abs(slope) / (k * area_cm2 * concentration_mol_cm3)) ** 2


def diffusion_from_scans(scan_rates_v_s, peak_currents_a, area_cm2, concentration_mol_cm3, n=1, temperature_k=298.15):
    """Convenience wrapper: fit the slope and return D (cm^2 s^-1)."""
    return diffusion_coefficient(peak_slope(scan_rates_v_s, peak_currents_a), area_cm2,
                                 concentration_mol_cm3, n, temperature_k)
