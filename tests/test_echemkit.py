import math

import numpy as np
import pytest

from echemkit import cv, eis, gitt, loading, peel, raman


# ---------- loading ----------
def test_areal_capacity_roundtrip():
    # 96 mg cm^-2 NCM811 at 210 mAh g^-1 ~ 20 mAh cm^-2
    assert loading.areal_capacity(96, 210) == pytest.approx(20.16)
    assert loading.mass_loading(18, 210) == pytest.approx(85.714, rel=1e-4)


def test_density_thickness_consistent():
    rho = loading.electrode_density(27.5, 0.8, 110)
    assert rho == pytest.approx(3.125, rel=1e-3)
    assert loading.thickness(27.5, 0.8, rho) == pytest.approx(110)


def test_cell_capacity_double_stacked():
    # 34 x 34 mm, 18 mAh cm^-2, two cathode faces -> ~416 mAh
    assert loading.cell_capacity(18, 3.4 * 3.4, 2) == pytest.approx(416.16)
    assert loading.np_ratio(20, 18) == pytest.approx(1.111, rel=1e-3)


# ---------- eis ----------
def test_bulk_resistance_interpolates_crossing():
    zr = [2.0, 3.0, 4.0, 5.0]
    zi = [-1.0, 1.0, 2.0, 3.0]
    assert eis.bulk_resistance(zr, zi) == pytest.approx(2.5)


def test_ionic_conductivity():
    # 25 um, 1 ohm, 1 cm^2 -> 2.5e-3 S/cm
    assert eis.ionic_conductivity(1.0, 25, 1.0) == pytest.approx(2.5e-3)


def test_thin_film_conductivity():
    # bare 0.3958 mS/cm, coated 0.2985 mS/cm, 25 um separator, 30 nm film
    s = eis.thin_film_conductivity(0.3958e-3, 0.2985e-3, 25, 30)
    assert 1.0e-6 < s < 2.0e-6


def test_thin_film_requires_extra_resistance():
    with pytest.raises(ValueError):
        eis.thin_film_conductivity(1e-3, 2e-3, 25, 30)


# ---------- gitt ----------
def test_gitt_formula():
    d = gitt.diffusion_coefficient(600, 0.01, 0.05, 1e-4)
    assert d == pytest.approx(4 / (math.pi * 600) * 1e-8 * 0.04)


def test_gitt_particle_form():
    d1 = gitt.diffusion_coefficient_particle(600, 0.01, 0.05, 5.0)
    d2 = gitt.diffusion_coefficient(600, 0.01, 0.05, 5e-4 / 3)
    assert d1 == pytest.approx(d2)


def _synthetic_gitt():
    t, v, i = [], [], []
    e_rest = 3.70
    time = 0.0
    for k in range(3):
        for _ in range(5):            # rest
            t.append(time); v.append(e_rest); i.append(0.0); time += 60
        for s in range(10):           # pulse: IR jump 0.02 V then linear rise 0.03 V
            t.append(time); v.append(e_rest + 0.02 + 0.03 * s / 9); i.append(1e-3); time += 60
        e_rest += 0.01
    for _ in range(5):
        t.append(time); v.append(e_rest); i.append(0.0); time += 60
    return np.array(t), np.array(v), np.array(i)


def test_find_and_analyze_pulses():
    t, v, i = _synthetic_gitt()
    assert len(gitt.find_pulses(t, i)) == 3
    res = gitt.analyze_pulses(t, v, i)
    assert len(res) == 2
    assert res[0]["delta_es"] == pytest.approx(0.01)
    assert res[0]["tau"] == pytest.approx(540)
    assert res[0]["delta_et"] == pytest.approx(0.03 * 8 / 9)


# ---------- cv ----------
def test_randles_sevcik_constant():
    assert cv.randles_sevcik_constant() == pytest.approx(2.69e5, rel=5e-3)


def test_cv_roundtrip():
    d_true, a, c = 1e-9, 1.13, 0.0491
    k = cv.randles_sevcik_constant()
    rates = np.array([0.1, 0.2, 0.3, 0.5]) * 1e-3
    ip = k * a * c * math.sqrt(d_true) * np.sqrt(rates)
    assert cv.diffusion_from_scans(rates, ip, a, c) == pytest.approx(d_true, rel=1e-6)


# ---------- raman ----------
def _spectrum(eg, a1g):
    x = np.linspace(350, 650, 601)
    y = 0.1 + 0.0005 * (x - 350)
    y += eg * np.exp(-((x - 475) / 10) ** 2) + a1g * np.exp(-((x - 550) / 12) ** 2)
    return x, y


def test_eg_a1g_ratio():
    x, y = _spectrum(1.0, 1.0)
    assert raman.eg_a1g_ratio(x, y) == pytest.approx(1.0, rel=0.03)
    x, y = _spectrum(0.89, 1.0)
    assert raman.eg_a1g_ratio(x, y) == pytest.approx(0.89, rel=0.03)


def test_uniformity():
    assert raman.uniformity(1.01, 0.98) == pytest.approx(0.970, rel=1e-3)


# ---------- peel ----------
def test_unit_conversion():
    assert peel.convert(1.87, "N/mm") == pytest.approx(1870)
    assert peel.convert(218, "N/m", "N/cm") == pytest.approx(2.18)
    assert peel.convert(1.0, "gf/mm") == pytest.approx(9.80665)


def test_peel_strength_excludes_initial_peak():
    d = np.linspace(0, 30, 301)
    f = np.full_like(d, 0.218)        # 0.218 N on a 1 mm-wide strip -> 218 N/m
    f[d < 2] = 1.0                    # initial peak
    mean, std = peel.peel_strength(d, f, width_mm=1.0, start_mm=5)
    assert mean == pytest.approx(218)
    assert std == pytest.approx(0, abs=1e-9)
