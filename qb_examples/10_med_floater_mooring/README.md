# Pontoon and mooring optimization of the floating MED 15 MW turbine

Optimizes the size of the lower pontoons and the length of the mooring lines with QBlade, with constraints on platform pitch, heave period, line length and mooring fatigue.

Run it with `python weis_driver.py` after setting the path to the QBlade library in the modeling options or in `QBLADE_DLL_PATH`. The load cases and the number of iterations are kept small so that it runs quickly. They are not suitable for a design. The start design does not fulfil all constraints.

## Turbine

`MED-15-300-RWT.yaml` is derived from the MED-15-300-RWT v1.1.2, converted to windIO 2. The thickness of the inner blade skin is corrected.

The most up-to-date design, the documentation and the references to cite are in the [MED-15-300-RWT repository](https://github.com/UNIFI-Wind-Energy/MED-15-300-RWT). Please start from there for your own studies.

The MED-15-300-RWT is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This applies to the turbine files in this folder and not to the QBtoWEIS code.
