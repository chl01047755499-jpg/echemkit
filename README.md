# echemkit

Small, dependency-light Python helpers for **battery electrode analysis**: the
calculations that get redone by hand in every lab notebook when comparing
binders, coatings and thick electrodes.

Only `numpy` is required.

## What it does

| Module | Calculation |
|---|---|
| `loading` | mass loading ↔ areal capacity, electrode density ↔ thickness, cell capacity, N/P ratio |
| `eis` | bulk resistance from a Nyquist plot, ionic conductivity σ = L/(R·A), thin-film conductivity from series-resistance difference |
| `gitt` | Li⁺ diffusion coefficient (Weppner–Huggins), automatic pulse detection in raw GITT records |
| `cv` | Li⁺ diffusion coefficient from peak current vs. √(scan rate) (Randles–Sevcik) |
| `raman` | baseline-corrected Eg/A1g ratio of layered oxides (local SOC, top vs. bottom of thick electrodes) |
| `peel` | plateau-averaged peel strength and unit conversion (N m⁻¹, N mm⁻¹, gf mm⁻¹ …) |

## Install

```bash
pip install git+https://github.com/chl01047755499-jpg/echemkit.git
```

or clone and `pip install -e .`

## Examples

```python
from echemkit import loading, eis, gitt, cv, raman, peel

# Mass loading needed for 18 mAh cm^-2 with NCM811 at 210 mAh g^-1
loading.mass_loading(18, 210)                 # -> 85.7 mg cm^-2

# Electrode density from loading, active fraction and coating thickness
loading.electrode_density(27.5, 0.8, 110)     # -> 3.13 g cm^-3

# Ionic conductivity of a blocking cell
eis.ionic_conductivity(resistance_ohm=0.40, thickness_um=25, area_cm2=1.0)

# Conductivity of a 30 nm coating on a spacer, from bare vs. coated cells
eis.thin_film_conductivity(sigma_bare=3.958e-4, sigma_coated=2.985e-4,
                           separator_um=25, film_nm=30)   # ~1.5e-6 S cm^-1 (lower bound)

# GITT: analyse every pulse in a raw record, then convert to D
pulses = gitt.analyze_pulses(time_s, voltage, current)
D = [gitt.diffusion_coefficient_particle(p["tau"], p["delta_es"], p["delta_et"], radius_um=5)
     for p in pulses]

# CV: D from peak currents at several scan rates (V s^-1, A)
cv.diffusion_from_scans(rates, peak_currents, area_cm2=1.13, concentration_mol_cm3=0.049)

# Raman: Eg/A1g at the top and bottom of a charged thick electrode
top = raman.eg_a1g_ratio(shift_top, intensity_top)
bottom = raman.eg_a1g_ratio(shift_bottom, intensity_bottom)
raman.uniformity(top, bottom)                 # 1.0 = uniform local SOC

# Peel test: average the steady region, skip the initial peak
peel.peel_strength(distance_mm, force_n, width_mm=10, start_mm=5)   # (mean, std) in N m^-1
peel.convert(1.87, "N/mm", "N/m")             # -> 1870
```

## Notes and assumptions

* `eis.thin_film_conductivity` assigns the whole extra resistance of the coated
  cell to the film, including interfacial resistance, so the value is a lower
  bound of the intrinsic film conductivity. A thickness series gives a cleaner
  separation (slope = film, intercept = interface).
* The Weppner–Huggins form assumes τ ≪ L²/D and a linear E vs. √t response
  during the pulse. Check this before trusting absolute values.
* The Randles–Sevcik constant is computed for the given temperature
  (≈ 2.69 × 10⁵ for n = 1 at 25 °C). The resulting D is an apparent value that
  depends on the area and concentration you choose.
* Raman windows default to 450–500 cm⁻¹ (Eg) and 520–580 cm⁻¹ (A1g) with a linear
  baseline over 400–620 cm⁻¹; adjust for your material.

## Tests

```bash
pip install -e . pytest
pytest
```

## License

MIT
