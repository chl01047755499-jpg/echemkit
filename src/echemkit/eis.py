"""Ionic conductivity from electrochemical impedance spectroscopy.

Typical use: a blocking cell (SUS | separator + electrolyte | SUS) or a coated
spacer (SUS@film | separator + electrolyte | SUS). The bulk resistance R_b is
read where the Nyquist plot meets the real axis at high frequency.
"""

import numpy as np


def bulk_resistance(z_real, z_imag_neg):
    """High-frequency real-axis intercept (ohm) of a Nyquist plot.

    Parameters
    ----------
    z_real : array of Z' (ohm)
    z_imag_neg : array of -Z'' (ohm), same order as z_real

    Returns the Z' value where -Z'' crosses zero (linear interpolation between
    the two points that bracket the crossing). If the data never cross zero,
    the Z' of the point with the smallest |-Z''| is returned.
    """
    zr = np.asarray(z_real, dtype=float)
    zi = np.asarray(z_imag_neg, dtype=float)
    if zr.shape != zi.shape or zr.size < 2:
        raise ValueError("z_real and z_imag_neg must be arrays of equal length >= 2")
    order = np.argsort(zr)
    zr, zi = zr[order], zi[order]
    sign = np.sign(zi)
    idx = np.where(np.diff(sign) != 0)[0]
    if idx.size:
        i = idx[0]
        x0, x1, y0, y1 = zr[i], zr[i + 1], zi[i], zi[i + 1]
        if y1 == y0:
            return float(x0)
        return float(x0 - y0 * (x1 - x0) / (y1 - y0))
    return float(zr[np.argmin(np.abs(zi))])


def ionic_conductivity(resistance_ohm, thickness_um, area_cm2):
    """sigma (S cm^-1) = L / (R * A)."""
    if resistance_ohm <= 0 or area_cm2 <= 0:
        raise ValueError("resistance and area must be positive")
    return (thickness_um * 1e-4) / (resistance_ohm * area_cm2)


def area_specific_resistance(conductivity_s_cm, thickness_um):
    """Area-specific resistance (ohm cm^2) of a layer = L / sigma."""
    if conductivity_s_cm <= 0:
        raise ValueError("conductivity must be positive")
    return (thickness_um * 1e-4) / conductivity_s_cm


def thin_film_conductivity(sigma_bare, sigma_coated, separator_um, film_nm):
    """Conductivity (S cm^-1) of a thin film estimated from the series-resistance difference.

    Both cells are evaluated with the same reference thickness (the separator),
    so sigma_bare and sigma_coated are the apparent conductivities reported for
    the bare and coated cells. The extra area-specific resistance of the coated
    cell is assigned to the film:

        ASR_film = L_sep/sigma_coated - L_sep/sigma_bare
        sigma_film = L_film / ASR_film

    The result includes any film/electrode interfacial resistance, so treat it
    as a lower bound of the intrinsic film conductivity.
    """
    asr_bare = area_specific_resistance(sigma_bare, separator_um)
    asr_coated = area_specific_resistance(sigma_coated, separator_um)
    delta = asr_coated - asr_bare
    if delta <= 0:
        raise ValueError("coated cell must be more resistive than the bare cell")
    return (film_nm * 1e-7) / delta
