"""Monopile fatigue: QBlade load channels fed to TowerFatiguePostFrame."""
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import openmdao.api as om
import pandas as pd

from weis.aeroelasticse.openmdao_qblade import QBLADELoadCases
from weis.aeroelasticse.tower_fatigue_post import TowerFatiguePostFrame

# Local z from the pile base: 30 m embedded, mudline at 30, transition piece at 85 m.
Z_FULL = np.array([0.0, 30.0, 50.0, 65.0, 85.0])
MUDLINE = 30.0


def _channels(z_full):
    wrapper = SimpleNamespace(
        qb_vt={"QBladeOcean": {"SUB_Sensors": [1, 2, 3, 3]}},
        Z_out_QBO_mpl=[0.0, 20 / 55, 35 / 55, 1.0],
    )
    wrapper._qblade_monopile_sensor_names = lambda: QBLADELoadCases._qblade_monopile_sensor_names(wrapper)
    return QBLADELoadCases._build_qblade_monopile_fatigue_load_channels(wrapper, z_full, MUDLINE)


class TestMonopileFatigue(unittest.TestCase):
    def test_channel_positions_and_names(self):
        channels = _channels(Z_FULL)
        np.testing.assert_allclose([c["twr_sec_pos"] for c in channels], np.array([0, 30, 50, 65, 85]) / 85)
        # The embedded base repeats the mudline sensor; the top sensor is at its member end.
        self.assertEqual(channels[0]["keys"], channels[1]["keys"])
        self.assertEqual(channels[1]["keys"]["My"], "Y_l Mom. SUB_member_0 pos 0.000")
        self.assertEqual(channels[-1]["keys"]["Fz"], "Z_l For. SUB_member_2 pos 1.000")
        # Without an embedded segment nothing is added.
        self.assertEqual(len(_channels(Z_FULL[1:])), 4)

    def test_damage_matches_hand_calculation(self):
        n_full, t, d = Z_FULL.size, 0.08, 10.0
        amplitude, period, duration = 100.0e3, 10.0, 600.0  # kNm, s, s
        time = np.arange(0.0, duration + 0.05, 0.1)
        moment = amplitude * np.sin(2.0 * np.pi * time / period)
        channels = _channels(Z_FULL)

        with tempfile.TemporaryDirectory() as ts_dir:
            data = {"Time": time}
            for channel in channels:
                data[channel["keys"]["Fz"]] = np.zeros_like(time)
                data[channel["keys"]["Mx"]] = np.zeros_like(time)
                data[channel["keys"]["My"]] = moment
            pd.DataFrame(data).to_parquet(f"{ts_dir}/case.parquet")

            prob = om.Problem(reports=False)
            comp = prob.model.add_subsystem("post", TowerFatiguePostFrame(n_full=n_full, sn_model="linear"))
            prob.setup()
            prob.set_val("post.z_full", Z_FULL)
            prob.set_val("post.outer_diameter_full", np.full(n_full, d))
            prob.set_val("post.t_full", np.full(n_full - 1, t))
            for key, value in {
                "ts_dir": ts_dir, "case_names": ("case",), "case_probability": (1.0,),
                "case_files": ("case.parquet",), "load_channels": tuple(channels),
            }.items():
                prob.set_val(f"post.tower_fatigue_{key}", value)
            prob.run_model()
            damage = prob.get_val("post.fatigue_damage")

        stress_range = 2 * amplitude * 1e3 * (d / 2) / (np.pi / 64 * (d**4 - (d - 2 * t) ** 4)) / 1e6  # MPa
        stress_range *= (t / 0.025) ** 0.2
        cycles = 25 * 365.25 * 24 * 3600 / period
        expected = cycles * stress_range**3 / 10**12.010
        # Uniform moment: every section, embedded one included, gets the same damage.
        np.testing.assert_allclose(damage, expected, rtol=0.05)


if __name__ == "__main__":
    unittest.main()
