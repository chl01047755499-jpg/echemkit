"""Mass loading, areal capacity, electrode density and thickness.

Units used throughout:
    mass loading      mg cm^-2  (active material per electrode area)
    specific capacity mAh g^-1
    areal capacity    mAh cm^-2
    density           g cm^-3
    thickness         um
"""


def areal_capacity(mass_loading, specific_capacity):
    """Areal capacity (mAh cm^-2) = mass loading (mg cm^-2) x specific capacity (mAh g^-1) / 1000."""
    return mass_loading * specific_capacity / 1000.0


def mass_loading(areal_cap, specific_capacity):
    """Active-material mass loading (mg cm^-2) needed for a given areal capacity (mAh cm^-2)."""
    if specific_capacity <= 0:
        raise ValueError("specific_capacity must be positive")
    return areal_cap / specific_capacity * 1000.0


def total_loading(active_loading, active_fraction):
    """Total coating loading (mg cm^-2) from active-material loading and its mass fraction (0-1)."""
    if not 0 < active_fraction <= 1:
        raise ValueError("active_fraction must be in (0, 1]")
    return active_loading / active_fraction


def electrode_density(active_loading, active_fraction, thickness_um):
    """Coating density (g cm^-3) from active loading (mg cm^-2), active fraction and coating thickness (um)."""
    if thickness_um <= 0:
        raise ValueError("thickness_um must be positive")
    total_g_cm2 = total_loading(active_loading, active_fraction) / 1000.0
    return total_g_cm2 / (thickness_um * 1e-4)


def thickness(active_loading, active_fraction, density):
    """Coating thickness (um) from active loading (mg cm^-2), active fraction and density (g cm^-3)."""
    if density <= 0:
        raise ValueError("density must be positive")
    total_g_cm2 = total_loading(active_loading, active_fraction) / 1000.0
    return total_g_cm2 / density * 1e4


def cell_capacity(areal_cap, area_cm2, n_cathode_faces=1):
    """Cell capacity (mAh) from areal capacity, electrode area (cm^2) and number of cathode faces."""
    return areal_cap * area_cm2 * n_cathode_faces


def np_ratio(anode_areal_cap, cathode_areal_cap):
    """Negative-to-positive capacity ratio."""
    if cathode_areal_cap <= 0:
        raise ValueError("cathode_areal_cap must be positive")
    return anode_areal_cap / cathode_areal_cap
