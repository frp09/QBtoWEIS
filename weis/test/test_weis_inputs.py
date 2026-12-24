import unittest
from unittest import mock

import numpy as np

from wisdem.glue_code.gc_LoadInputs import WindTurbineOntologyPython

from weis.glue_code.gc_LoadInputs import WindTurbineOntologyPythonWEIS, custom_line_properties
from weis.inputs.validation import load_analysis_yaml


def make_mooring_ontology(line_type):
    properties = {name: 10.0 for name in custom_line_properties}
    wt = object.__new__(WindTurbineOntologyPythonWEIS)
    wt.wt_init = {
        "airfoils": [],
        "components": {
            "mooring": {
                "lines": [{"name": "line1", "line_type": "main"}],
                "line_types": [dict(properties, name="main", type=line_type, diameter=0.1)],
            }
        },
    }
    wt.modeling_options = {"flags": {"blade": False, "mooring": True, "TMDs": False}, "user_elastic": {"blade": False}}
    return wt


class TestAnalysisOptions(unittest.TestCase):
    def test_user_merit_figure(self):
        """A user-defined merit figure replaces the standard one and gets the defaults of the schema"""
        options = load_analysis_yaml({"merit_figure_user": {"name": "aeroelastic_qblade.AEP", "max_flag": True}})
        self.assertEqual(options["merit_figure_user"], [{"name": "aeroelastic_qblade.AEP", "max_flag": True, "ref": 1}])
        self.assertEqual(options["merit_figure"], "none")
        self.assertEqual(load_analysis_yaml({"merit_figure": "tower_mass"})["merit_figure"], "tower_mass")

    def test_angle_units(self):
        """Limits in radians of WEIS 1.x are reported"""
        for limit, warnings in [(0.035, 1), (2.0, 0)]:
            twist = {"flag": True, "max_decrease": limit, "max_increase": limit}
            with mock.patch("weis.inputs.validation.logger.warning") as warning:
                load_analysis_yaml({"design_variables": {"blade": {"aero_shape": {"twist": twist}}}})
            self.assertEqual(warning.call_count, warnings)


class TestMooringLines(unittest.TestCase):
    def test_update_custom_line(self):
        """The properties of a custom line are written with the optimized diameter"""
        wt = make_mooring_ontology("custom")
        wt_opt = {f"mooring.{var}": np.array([12.0]) for var in custom_line_properties.values()}
        with mock.patch.object(WindTurbineOntologyPython, "update_ontology"):
            wt.update_ontology(wt_opt)
        line_type = wt.wt_init["components"]["mooring"]["line_types"][0]
        self.assertEqual([line_type[name] for name in custom_line_properties], [12.0] * len(custom_line_properties))

    def test_line_types(self):
        with mock.patch.object(WindTurbineOntologyPython, "set_openmdao_vectors"):
            make_mooring_ontology("chain").set_openmdao_vectors()
            with self.assertRaises(ValueError):
                make_mooring_ontology("polyester").set_openmdao_vectors()


if __name__ == "__main__":
    unittest.main()
