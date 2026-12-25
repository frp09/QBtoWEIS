import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from wisdem.glue_code.gc_LoadInputs import WindTurbineOntologyPython

from weis.glue_code.gc_LoadInputs import WindTurbineOntologyPythonWEIS
from weis.inputs.windIO1_to_windIO2 import convert_layer_widths, convert_mooring, convert_polars, run_windio_converter


def make_turbine():
    """Blade with a circular section of unit chord perimeter pi and a chord of 2 m"""
    theta = np.linspace(0.0, 2.0 * np.pi, 401)
    circle = {
        "name": "circle",
        "relative_thickness": 1.0,
        "coordinates": {"x": (0.5 + 0.5 * np.cos(theta)).tolist(), "y": (0.5 * np.sin(theta)).tolist()},
    }
    thick = dict(circle, name="thick", relative_thickness=0.99)
    grid = [0.0, 1.0]
    layers = [
        {"name": "start", "width": {"grid": grid, "values": [1.0, 0.5]}, "start_nd_arc": {"grid": grid, "values": [0.2, 0.2]}},
        {"name": "end", "width": {"grid": grid, "values": [1.0, 0.5]}, "end_nd_arc": {"grid": grid, "values": [0.8, 0.8]}},
        {"name": "fixed", "width": {"grid": grid, "values": [1.0, 0.5]}, "start_nd_arc": {"fixed": "TE"}},
    ]
    outer = {
        "airfoil_position": {"grid": grid, "labels": ["circle", "thick"]},
        "chord": {"grid": grid, "values": [2.0, 2.0]},
    }
    blade = {"outer_shape_bem": outer, "internal_structure_2d_fem": {"layers": layers}}
    return {"airfoils": [circle, thick], "components": {"blade": blade}}


class TestWindIOConversion(unittest.TestCase):
    def test_layer_widths(self):
        turbine = make_turbine()
        convert_layer_widths(turbine)
        start, end, fixed = turbine["components"]["blade"]["internal_structure_2d_fem"]["layers"]

        width_nd = np.array([1.0, 0.5]) / (2.0 * np.pi)
        np.testing.assert_allclose(start["end_nd_arc"]["values"], 0.2 + width_nd, rtol=1e-3)
        np.testing.assert_allclose(end["start_nd_arc"]["values"], 0.8 - width_nd, rtol=1e-3)
        self.assertNotIn("width", start)
        self.assertIn("width", fixed)  # converted by windIO

    def test_layer_start_and_end(self):
        """Start and end position are kept when both are given, also if the width does not match"""
        turbine = make_turbine()
        layer = turbine["components"]["blade"]["internal_structure_2d_fem"]["layers"][0]
        layer["end_nd_arc"] = {"grid": [0.0, 1.0], "values": [0.3, 0.25]}
        convert_layer_widths(turbine)
        self.assertEqual(layer["start_nd_arc"]["values"], [0.2, 0.2])
        self.assertEqual(layer["end_nd_arc"]["values"], [0.3, 0.25])
        self.assertNotIn("width", layer)

    def test_mooring_diameter(self):
        lines = [{"type": "chain", "diameter": 0.1}, {"type": "chain_stud", "diameter": 0.1}, {"type": "custom", "diameter": 0.1}]
        convert_mooring({"components": {"mooring": {"line_types": lines}}})
        np.testing.assert_allclose([line["diameter"] for line in lines], [0.18, 0.189, 0.1])

    def test_polars(self):
        polars = [{"re_sets": [{"re": re, "id": i}]} for i, re in enumerate([3e6, 6e6, 3e6])]
        turbine = {"airfoils": [{"name": "af", "polars": polars}]}
        convert_polars(turbine)
        self.assertEqual(len(turbine["airfoils"][0]["polars"]), 1)
        self.assertEqual([re_set["id"] for re_set in turbine["airfoils"][0]["polars"][0]["re_sets"]], [0, 1])

    def test_converter_errors(self):
        """The windIO converter only prints its errors, the blade would be left without webs and layers"""
        converter = mock.Mock()
        converter.convert.side_effect = lambda: print("Blade component could not be converted successfully. Please check.")
        with tempfile.TemporaryDirectory() as folder:
            filename = os.path.join(folder, "turbine.yaml")
            open(filename, "w").close()
            with self.assertRaises(RuntimeError):
                run_windio_converter(converter, filename)
            self.assertFalse(os.path.exists(filename))
        converter.convert.side_effect = lambda: print("Blade converted successfully")
        run_windio_converter(converter, "")

    def test_reynolds_interpolation(self):
        """The aero tables are interpolated on Re when an airfoil has several Reynolds numbers"""
        for n_re, expected in [(1, 1), (2, 2)]:
            wt = object.__new__(WindTurbineOntologyPythonWEIS)
            wt.wt_init = {"airfoils": [{"name": "af", "polars": [{"re_sets": [{"re": 3e6 * (i + 1)} for i in range(n_re)]}]}]}
            wt.modeling_options = {
                "flags": {"blade": True, "mooring": False},
                "user_elastic": {"blade": False},
                "WISDEM": {"RotorSE": {"AFTabMod": 1}},
            }
            with mock.patch.object(WindTurbineOntologyPython, "set_openmdao_vectors"):
                wt.set_openmdao_vectors()
            self.assertEqual(wt.modeling_options["WISDEM"]["RotorSE"]["AFTabMod"], expected)


if __name__ == "__main__":
    unittest.main()
