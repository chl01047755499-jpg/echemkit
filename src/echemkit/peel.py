"""Peel-test helpers: plateau averaging and unit conversion.

Peel strength is force per sample width. Common units:
    N m^-1, N cm^-1, N mm^-1, gf mm^-1
"""

import numpy as np

G0 = 9.80665  # m s^-2

_TO_N_PER_M = {
    "N/m": 1.0,
    "N/cm": 100.0,
    "N/mm": 1000.0,
    "gf/mm": G0,          # 1 gf/mm = 9.80665e-3 N / 1e-3 m
    "gf/cm": G0 / 10.0,
    "gf/20mm": G0 / 20.0,
    "gf/12mm": G0 / 12.0,
}


def convert(value, from_unit, to_unit="N/m"):
    """Convert a peel strength between units listed in _TO_N_PER_M."""
    try:
        return value * _TO_N_PER_M[from_unit] / _TO_N_PER_M[to_unit]
    except KeyError as exc:
        raise ValueError(f"unknown unit {exc}; use one of {sorted(_TO_N_PER_M)}") from None


def plateau_mean(distance_mm, force, start_mm=5.0, end_mm=None):
    """Mean and standard deviation of force over the steady peeling region.

    The initial peak (tape tension, crack initiation) is excluded by starting
    the average at `start_mm`.
    """
    d = np.asarray(distance_mm, dtype=float)
    f = np.asarray(force, dtype=float)
    end_mm = d.max() if end_mm is None else end_mm
    m = (d >= start_mm) & (d <= end_mm)
    if not m.any():
        raise ValueError("no data in the plateau window")
    return float(f[m].mean()), float(f[m].std(ddof=1) if m.sum() > 1 else 0.0)


def peel_strength(distance_mm, force_n, width_mm, start_mm=5.0, end_mm=None):
    """Average peel strength (N m^-1) from raw force (N) and sample width (mm)."""
    if width_mm <= 0:
        raise ValueError("width must be positive")
    mean, std = plateau_mean(distance_mm, force_n, start_mm, end_mm)
    scale = 1000.0 / width_mm
    return mean * scale, std * scale
