"""
Convert a windIO 1.0 turbine file (WEIS 1.x, WISDEM 3.x) to windIO 2.1 (WEIS 2.x, WISDEM 4.x).

The conversion itself is done by the converter of the windIO package. This script corrects what that converter
loses or changes without a warning, so that WISDEM 4.x sees the same turbine as WISDEM 3.x:
    - layers with a start (or end) position and a width: WISDEM 4.x cannot combine them, the other end is computed
    - layers with start, end and width: start and end are kept as they are, WISDEM 3.x used the width instead of the end
    - layers with a width that are fixed at the trailing edge: the reference to their other end is missing
    - polars at several Reynolds numbers: kept together as one configuration
    - rotor diameter: in windIO 2 it is multiplied by the cosine of the cone angle, the blade length stays the same
    - chain diameter: nominal in windIO 1, volume-equivalent in windIO 2
    - drivetrain and control entries that the converter does not know

Site, plant, cost and thrust shaving data are not part of windIO 2 files. They are saved to <output>_modeling.yaml, from where they
can be copied to the modeling options.

Usage: python windIO1_to_windIO2.py -i turbine_v1.yaml -o turbine_v2.yaml
"""

import argparse
import io
import os
from contextlib import redirect_stdout
from copy import deepcopy

import numpy as np
import windIO
from scipy.interpolate import PchipInterpolator
from windIO.converters.windIO2windIO import v1p0_to_v2p0, v2p0_to_v2p1
from wisdem.commonse.utilities import arc_length

from weis.inputs.validation import load_geometry_yaml

# Drivetrain names of windIO 1 files that the windIO converter does not look for: windIO 1 name, windIO 2 group and name
drivetrain_names = [
    ("distance_hub_mb", "outer_shape", "distance_hub_mb"),
    ("distance_mb_mb", "outer_shape", "distance_mb_mb"),
    ("gearbox_length_user", "gearbox", "length"),
    ("gearbox_radius_user", "gearbox", "radius"),
    ("gearbox_mass_user", "gearbox", "mass"),
    ("generator_length", "generator", "length"),
    ("generator_rpm_efficiency_user", "generator", "rpm_efficiency"),
]

# Ratio between the volume-equivalent and the nominal diameter of chains, as in WISDEM 4.x
volume_equivalent_diameter = {"chain": 1.8, "chain_stud": 1.89}


def section_perimeter(blade, airfoils, grid):
    """Perimeter of the blade sections, from the unit-chord perimeter of the airfoils interpolated over the thickness"""
    outer = blade["outer_shape_bem"]
    database = {af["name"]: af for af in airfoils}
    labels = outer["airfoil_position"]["labels"]
    rthick = np.array([database[name]["relative_thickness"] for name in labels])
    perimeter = np.array(
        [arc_length(np.c_[database[name]["coordinates"]["x"], database[name]["coordinates"]["y"]])[-1] for name in labels]
    )

    rthick_grid = PchipInterpolator(outer["airfoil_position"]["grid"], rthick)(grid)
    rthick_unique, idx = np.unique(rthick, return_index=True)
    chord = PchipInterpolator(outer["chord"]["grid"], outer["chord"]["values"])(grid)
    return chord * PchipInterpolator(rthick_unique, perimeter[idx])(np.clip(rthick_grid, rthick_unique[0], rthick_unique[-1]))


def convert_layer_widths(turbine):
    """Replace the width of the layers by their start and end position, as computed by WISDEM 3.x, unless both are given"""
    blade = turbine["components"]["blade"]
    for layer in blade["internal_structure_2d_fem"]["layers"]:
        # Same priority as WISDEM 3.x: offset and rotation, midpoint at the leading or trailing edge, start or end position
        has_offset = all(key in layer for key in ["rotation", "offset_y_pa", "side"])
        has_midpoint = "fixed" in layer.get("midpoint_nd_arc", {})
        has_start = "start_nd_arc" in layer
        has_end = "end_nd_arc" in layer
        is_fixed = any("fixed" in layer.get(key, {}) for key in ["start_nd_arc", "end_nd_arc"])
        if "width" not in layer or has_offset or has_midpoint or is_fixed or not (has_start or has_end):
            continue

        # Both positions are given: they are the layup that SONATA uses, the width is redundant
        if has_start and has_end:
            for key in ["width", "midpoint_nd_arc", "offset_y_pa", "rotation"]:
                layer.pop(key, None)
            continue

        known, other, sign = ("start_nd_arc", "end_nd_arc", 1.0) if has_start else ("end_nd_arc", "start_nd_arc", -1.0)
        grid = np.array(layer["width"]["grid"])
        position = np.interp(grid, layer[known]["grid"], layer[known]["values"])
        width_nd = np.array(layer["width"]["values"]) / section_perimeter(blade, turbine["airfoils"], grid)
        layer[other] = {"grid": grid.tolist(), "values": np.clip(position + sign * width_nd, 0.0, 1.0).tolist()}

        for key in ["width", "midpoint_nd_arc", "offset_y_pa", "rotation"]:
            layer.pop(key, None)


def convert_layer_anchors(turbine):
    """Layers fixed at the trailing edge with a width: the other end is defined by the anchor of the layer itself"""
    for layer in turbine["components"]["blade"]["structure"]["layers"]:
        for key in ["start_nd_arc", "end_nd_arc"]:
            if layer[key]["anchor"]["name"] == "not_defined":
                layer[key]["anchor"] = {"name": layer["name"], "handle": key}


def convert_polars(turbine):
    """Group the polars of an airfoil, one for each Reynolds number, in a single configuration"""
    for airfoil in turbine["airfoils"]:
        polars = airfoil["polars"]
        re_sets = {}
        for polar in polars:
            re_sets.setdefault(polar["re_sets"][0]["re"], polar["re_sets"][0])  # the first one if there are duplicates
        polars[0]["re_sets"] = list(re_sets.values())
        airfoil["polars"] = polars[:1]


def convert_mooring(turbine):
    """windIO 2 uses the volume-equivalent diameter of the lines, windIO 1 the nominal one"""
    for line in turbine["components"].get("mooring", {}).get("line_types", []):
        line["diameter"] *= volume_equivalent_diameter.get(line["type"].lower(), 1.0)


def convert_drivetrain(turbine_v1, turbine):
    nacelle_v1 = turbine_v1["components"]["nacelle"]
    drivetrain_v1 = nacelle_v1["drivetrain"]
    drivetrain = turbine["components"]["drivetrain"]
    if "generator" in nacelle_v1:
        drivetrain["generator"].update(nacelle_v1["generator"])
        drivetrain["generator"]["type"] = drivetrain["generator"].pop("generator_type")
        drivetrain["generator"].pop("generator_length", None)  # already converted to length
    for name_v1, group, name in drivetrain_names:
        if name_v1 in drivetrain_v1:
            drivetrain[group][name] = drivetrain_v1[name_v1]


def convert_controls(turbine_v1, turbine):
    control_v1 = turbine_v1["control"]
    control = turbine["control"]
    control["optimal_tsr"] = control_v1["torque"]["tsr"]
    control["max_torque_rate"] = control_v1["torque"]["max_torque_rate"]
    control["max_allowable_blade_tip_speed"] = control_v1["supervisory"]["maxTS"]
    control["peak_thrust_shaving"] = control_v1["pitch"].get("ps_percent", 1.0)
    control.pop("setpoint_smooth", None)
    turbine["assembly"]["cut_in_wind_speed"] = control_v1["supervisory"]["Vin"]
    turbine["assembly"]["cut_out_wind_speed"] = control_v1["supervisory"]["Vout"]


def modeling_data(turbine_v1):
    """Data that WISDEM 4.x reads from the modeling options"""
    # WISDEM 4.x connects the cost model whenever the blade is modeled, so it must be switched on
    data = {"Environment": turbine_v1.get("environment", {}), "WISDEM": {"LCOE": {"flag": True}}}
    data["WISDEM"]["RotorSE"] = {"max_pitch_perf_surfaces": 30.0}  # the default changed to 40 deg
    if "bos" in turbine_v1:
        data["WISDEM"]["BOS"] = turbine_v1["bos"]
    if "costs" in turbine_v1:
        data["WISDEM"]["LCOE"].update(turbine_v1["costs"])
    # In WEIS 2.x the peak thrust shaving of the rotor is taken from the ROSCO options
    data["ROSCO"] = {"ps_percent": turbine_v1["control"]["pitch"].get("ps_percent", 1.0)}
    return data


def leaves(data, path=""):
    """All numerical entries of a dictionary, with their path"""
    if isinstance(data, dict):
        for key in data:
            yield from leaves(data[key], f"{path}/{key}")
    elif isinstance(data, list) and data and isinstance(data[0], list):
        # windIO 2 stores the entries of the 6x6 matrices along the span
        for i, column in enumerate(zip(*data)):
            yield f"{path}/column{i}", np.array(column, dtype=float)
    elif isinstance(data, list) and data and isinstance(data[0], (dict, str)):
        for i, item in enumerate(data):
            yield from leaves(item, f"{path}/{item['name'] if isinstance(item, dict) and 'name' in item else i}")
    elif not isinstance(data, (str, bool, type(None))):
        yield path, np.atleast_1d(np.array(data, dtype=float))


def lost_entries(turbine_v1, *converted):
    """Entries of the windIO 1 file whose values are not found in the converted data, in the old or new units"""
    key = lambda values: tuple(np.round(values, 6))
    found = {key(values) for data in converted for _, values in leaves(data)}
    lost = []
    for path, values in leaves(turbine_v1):
        candidates = [values, np.rad2deg(values), values * 30.0 / np.pi]
        if np.any(values) and not any(key(v) in found for v in candidates):
            lost.append(path)
    return lost


def run_windio_converter(converter, filename):
    """The windIO converter only prints the errors of a component and leaves the component empty, stop instead"""
    with redirect_stdout(io.StringIO()) as log:
        converter.convert()
    print(log.getvalue())
    if "could not be converted successfully" in log.getvalue():
        os.remove(filename)
        raise RuntimeError(
            "The windIO converter failed. If start_nd_arc or end_nd_arc are missing, convert the output "
            "file of a WEIS 1.x run of this turbine instead, there the positions of all layers and webs are included."
        )


def convert(filename_v1, filename_v2):
    filename_v2 = os.path.abspath(filename_v2)
    turbine_v1 = windIO.load_yaml(filename_v1)

    turbine = deepcopy(turbine_v1)
    convert_layer_widths(turbine)
    windIO.yaml.write_yaml(turbine, filename_v2)
    run_windio_converter(v1p0_to_v2p0(filename_v2, filename_v2), filename_v2)
    run_windio_converter(v2p0_to_v2p1(filename_v2, filename_v2), filename_v2)

    turbine = windIO.load_yaml(filename_v2)
    turbine["windIO_version"] = "2.1"
    convert_layer_anchors(turbine)
    convert_polars(turbine)
    convert_mooring(turbine)
    convert_drivetrain(turbine_v1, turbine)
    convert_controls(turbine_v1, turbine)
    cone_angle = turbine_v1["components"]["hub"]["cone_angle"]
    turbine["assembly"]["rotor_diameter"] = float(turbine["assembly"]["rotor_diameter"] * np.cos(cone_angle))
    windIO.yaml.write_yaml(turbine, filename_v2)

    data = modeling_data(turbine_v1)
    windIO.yaml.write_yaml(data, os.path.splitext(filename_v2)[0] + "_modeling.yaml")

    load_geometry_yaml(filename_v2)  # validates the file
    lost = lost_entries(turbine_v1, turbine, data)
    print(f"{len(lost)} entries of {filename_v1} were changed or have no place in windIO 2, please check:")
    print("\n".join(lost))
    return lost


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a windIO 1.0 turbine file to windIO 2.1")
    parser.add_argument("-i", "--input", required=True, help="windIO 1.0 file")
    parser.add_argument("-o", "--output", required=True, help="windIO 2.1 file")
    args = parser.parse_args()
    convert(args.input, args.output)
