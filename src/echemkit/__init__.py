"""echemkit: small, dependency-light helpers for battery electrode analysis.

Modules
-------
loading : mass loading, areal capacity, electrode density and thickness
eis     : ionic conductivity from impedance (blocking cells, thin films)
gitt    : Li+ diffusion coefficient from GITT pulses (Weppner-Huggins)
cv      : Li+ diffusion coefficient from CV peak currents (Randles-Sevcik)
raman   : Eg/A1g intensity ratio of layered oxide cathodes (local SOC)
peel    : peel-test averaging and unit conversion
"""

from . import cv, eis, gitt, loading, peel, raman

__all__ = ["cv", "eis", "gitt", "loading", "peel", "raman"]
__version__ = "0.1.0"
