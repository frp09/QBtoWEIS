import numpy as np

# SONATA needs NumPy 1.26, where the function used by WEIS, WISDEM and pCrunch still has its old name
if not hasattr(np, "trapezoid"):
    np.trapezoid = np.trapz

from weis.main import weis_main
