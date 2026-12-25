# Tower optimization with fatigue constraints

Optimizes the tower of the floating MED 15 MW turbine with QBlade loads, including fatigue. The loads are frozen while the tower is optimized and updated in an outer loop.

Run it with `python run_weis_outer_loop_memory.py` after setting the path to the QBlade library in the modeling options or in `QBLADE_DLL_PATH`. The load cases and the number of iterations are kept small so that it runs quickly. They are not suitable for a design.

## Turbine

`MED-15-300-RWT.yaml` is derived from the MED-15-300-RWT v1.0.1, converted to windIO 2. This is an older version of the design.

The most up-to-date design, the documentation and the references to cite are in the [MED-15-300-RWT repository](https://github.com/UNIFI-Wind-Energy/MED-15-300-RWT). Please start from there for your own studies.

The MED-15-300-RWT is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This applies to the turbine files in this folder and not to the QBtoWEIS code.
