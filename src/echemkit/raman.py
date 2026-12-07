"""Eg/A1g intensity ratio of layered oxide cathodes (e.g. NCM811).

The Eg (~475 cm^-1, O-M-O bending) to A1g (~550 cm^-1, M-O stretching)
intensity ratio rises with the degree of delithiation, so comparing the ratio
at the top and bottom of a thick electrode shows whether it charged uniformly.
"""

import numpy as np

EG_WINDOW = (450.0, 500.0)
A1G_WINDOW = (520.0, 580.0)


def _baseline(x, y, lo, hi):
    """Linear baseline through the spectrum ends of [lo, hi]."""
    m = (x >= lo) & (x <= hi)
    xs, ys = x[m], y[m]
    if xs.size < 2:
        raise ValueError("not enough points in the fitting range")
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    k = max(1, xs.size // 20)
    x0, y0 = xs[:k].mean(), ys[:k].mean()
    x1, y1 = xs[-k:].mean(), ys[-k:].mean()
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def peak_intensity(shift, intensity, window, baseline_range=(400.0, 620.0)):
    """Baseline-corrected maximum intensity inside `window` (cm^-1)."""
    x = np.asarray(shift, dtype=float)
    y = np.asarray(intensity, dtype=float)
    yc = y - _baseline(x, y, *baseline_range)
    m = (x >= window[0]) & (x <= window[1])
    if not m.any():
        raise ValueError("no data points inside the peak window")
    return float(yc[m].max())


def eg_a1g_ratio(shift, intensity, eg_window=EG_WINDOW, a1g_window=A1G_WINDOW,
                 baseline_range=(400.0, 620.0)):
    """Eg/A1g peak-intensity ratio of one spectrum."""
    eg = peak_intensity(shift, intensity, eg_window, baseline_range)
    a1g = peak_intensity(shift, intensity, a1g_window, baseline_range)
    if a1g <= 0:
        raise ValueError("A1g peak not found above baseline")
    return eg / a1g


def uniformity(ratio_top, ratio_bottom):
    """Bottom/top ratio of Eg/A1g; 1.0 means identical local SOC."""
    if ratio_top <= 0:
        raise ValueError("ratio_top must be positive")
    return ratio_bottom / ratio_top
