# Monopile and tower optimization with fatigue constraints

Optimizes a monopile and the tower for the MED 15 MW rotor with QBlade loads, including fatigue of both.

Run it with `python weis_driver.py` after setting the path to the QBlade library in the modeling options or in `QBLADE_DLL_PATH`. The load cases and the number of iterations are kept small so that it runs quickly. They are not suitable for a design.

## Turbine

`MED-15-300-RWT_monopile.yaml` is derived from the MED-15-300-RWT v1.1.2, converted to windIO 2. The rotor is that of v1.1.2 with a corrected thickness of the inner blade skin. The monopile and the modified tower were made for this example and are not part of the reference turbine.

The most up-to-date design, the documentation and the references to cite are in the [MED-15-300-RWT repository](https://github.com/UNIFI-Wind-Energy/MED-15-300-RWT). Please start from there for your own studies.

The MED-15-300-RWT is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This applies to the turbine files in this folder and not to the QBtoWEIS code.
