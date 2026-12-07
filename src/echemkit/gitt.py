"""Li+ diffusion coefficient from the galvanostatic intermittent titration technique.

Weppner-Huggins approximation (valid when tau << L^2 / D):

    D = 4 / (pi * tau) * (L)^2 * (dEs / dEt)^2

where L is the characteristic diffusion length. Two common choices:
    * particle radius form:  L = r / 3   (spherical particles)
    * electrode form:        L = m_B * V_M / (M_B * S)
"""

import math

import numpy as np


def diffusion_coefficient(tau_s, delta_es, delta_et, length_cm):
    """D (cm^2 s^-1) from pulse time tau (s), steady-state change dEs (V),
    transient change dEt (V) and diffusion length (cm)."""
    if tau_s <= 0 or length_cm <= 0:
        raise ValueError("tau and length must be positive")
    if delta_et == 0:
        raise ValueError("delta_et must be non-zero")
    return 4.0 / (math.pi * tau_s) * length_cm ** 2 * (delta_es / delta_et) ** 2


def diffusion_coefficient_particle(tau_s, delta_es, delta_et, radius_um):
    """D (cm^2 s^-1) using L = r/3 for spherical particles of radius r (um)."""
    return diffusion_coefficient(tau_s, delta_es, delta_et, radius_um * 1e-4 / 3.0)


def diffusion_coefficient_electrode(tau_s, delta_es, delta_et, mass_g, molar_mass, molar_volume, area_cm2):
    """D (cm^2 s^-1) using L = m_B V_M / (M_B S).

    mass_g        active mass (g)
    molar_mass    M_B (g mol^-1)
    molar_volume  V_M (cm^3 mol^-1)
    area_cm2      electrode/electrolyte contact area S (cm^2)
    """
    length = mass_g * molar_volume / (molar_mass * area_cm2)
    return diffusion_coefficient(tau_s, delta_es, delta_et, length)


def find_pulses(time_s, current, threshold=None):
    """Return (start, end) index pairs of current pulses in a GITT record.

    A sample belongs to a pulse when |current| > threshold. The default
    threshold is 10 % of the maximum |current|.
    """
    i = np.abs(np.asarray(current, dtype=float))
    if threshold is None:
        threshold = 0.1 * i.max()
    on = i > threshold
    edges = np.diff(on.astype(int))
    starts = list(np.where(edges == 1)[0] + 1)
    ends = list(np.where(edges == -1)[0])
    if on[0]:
        starts = [0] + starts
    if on[-1]:
        ends = ends + [len(on) - 1]
    return list(zip(starts, ends))


def analyze_pulses(time_s, voltage, current, threshold=None, ir_points=1):
    """Extract tau, dEt and dEs for each pulse.

    For pulse k: dEt is the voltage change during the pulse after removing the
    IR jump (first `ir_points` samples), and dEs is the change between the
    relaxed voltage before pulse k and the relaxed voltage before pulse k+1.
    The last pulse is skipped because it has no following rest.

    Returns a list of dicts with keys tau, delta_et, delta_es, e_start.
    """
    t = np.asarray(time_s, dtype=float)
    v = np.asarray(voltage, dtype=float)
    pulses = find_pulses(t, current, threshold)
    out = []
    for k in range(len(pulses) - 1):
        s, e = pulses[k]
        s_next = pulses[k + 1][0]
        rest_before = v[s - 1] if s > 0 else v[s]
        rest_after = v[s_next - 1]
        a = min(s + ir_points, e)
        out.append({
            "tau": float(t[e] - t[s]),
            "delta_et": float(v[e] - v[a]),
            "delta_es": float(rest_after - rest_before),
            "e_start": float(rest_before),
        })
    return out
