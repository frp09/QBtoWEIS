import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from weis.aeroelasticse.openmdao_qblade import QBLADELoadCases

BLADE = [f"{x}_b RootBend. Mom. BLD_1" for x in "XYZ"]
TOWER = ["TwrBsM", "XtbMom", "YtbMom", "ZtbMom"]
MOORING = [f"Abs. For. MOO line{i} - {end}" for i in (1, 2) for end in ("Floater", "Ground")]


def _component(n_cases):
    comp = SimpleNamespace(
        n_blades=1,
        n_mooring_lines=2,
        mooring_fatigue_active=False,
        qb_vt={"QSim": {"DLCGenerator": True, "WNDTYPE": 1}},
        options={
            "modeling_options": {"QBlade": {"from_qblade": True}, "flags": {"mooring": True, "floating": True}},
            "opt_options": {"constraints": {"control": {"DEL_TwrBsMyt": {"max": 1.0}}}},
        },
    )
    comp._result_case_row_map = lambda *args: {i: i for i in range(n_cases)}
    return comp


def _weighted_del(labels, probabilities=None):
    """Mooring DELs [N] for cases with equal wind speed and a line tension DEL of 1, 2, 3, ... kN"""
    n = len(labels)
    probabilities = probabilities or [0.0] * n
    dlcs = SimpleNamespace(n_cases=n, cases=[SimpleNamespace(label=l, URef=10.0, probability=p) for l, p in zip(labels, probabilities)])
    values = {channel: np.ones(n) for channel in BLADE + TOWER}
    # Line 1 governed by the floater end, line 2 by the ground end with twice the load
    values.update(dict(zip(MOORING, [np.arange(1.0, n + 1), np.zeros(n), np.zeros(n), 2.0 * np.arange(1.0, n + 1)])))
    outputs = {"DEL_MoorTen": np.zeros(2)}
    table = pd.DataFrame(values)
    QBLADELoadCases.get_weighted_DELs(_component(n), table, table.copy(), {"turbine_class": "I"}, outputs, dlcs, [])
    return outputs["DEL_MoorTen"]


class TestMooringDEL(unittest.TestCase):
    def test_case_selection(self):
        np.testing.assert_allclose(_weighted_del(["1.1", "1.2", "6.1"]), [2.0e3, 4.0e3])  # 1.2 only
        np.testing.assert_allclose(_weighted_del(["1.1", "1.1", "6.1"]), [1.5e3, 3.0e3])  # 1.1, not the extreme case
        np.testing.assert_allclose(_weighted_del(["1.3", "1.6", "6.1"]), [2.0e3, 4.0e3])  # no fatigue DLC: all
        np.testing.assert_allclose(_weighted_del(["Custom", "Custom", "1.1"], [0.25, 0.75, 0.0]), [1.75e3, 3.5e3])

    def test_ratio_follows_breaking_load(self):
        # Also with frozen loads the ratios use the current breaking load
        outputs = {"Max_MoorLineTension": np.array([1.0e6, 2.0e6]), "DEL_MoorTen": np.array([1.0e5, 2.0e5])}
        for mbl in (1.0e7, 2.0e7):
            QBLADELoadCases._update_mooring_constraints(_component(1), {"mooring_MBL": np.full(2, mbl)}, outputs)
            np.testing.assert_allclose(outputs["DEL_MoorTen_ratio"], np.array([1.0e5, 2.0e5]) / mbl)
            np.testing.assert_allclose(outputs["moor_axial_load_ratio"], 2.4 * np.array([1.0e6, 2.0e6]) / mbl)


if __name__ == "__main__":
    unittest.main()
