import numpy as np
import openmdao.api as om
import pytest

import wisdem.commonse.cylinder_member as member
import weis.glue_code.glue_code  # noqa: F401  (applies the rectangular ghost-mass patch)

HEIGHT = 65.0
S_GHOST1 = 0.0846
S_GHOST2 = 0.9042


def run_member(shape, s_ghost1, s_ghost2):
    opt = {
        "n_height": [3],
        "n_layers": [1],
        "n_bulkheads": [0],
        "n_ballasts": [0],
        "n_axial_joints": [0],
        "outer_shape": [shape],
    }
    prob = om.Problem(reports=False)
    prob.model = member.MemberDetailed(column_options=opt, idx=0, n_mat=1, member_shape=shape)
    prob.setup()

    prob["s_in"] = np.linspace(0, 1, 3)
    prob["layer_thickness"] = 0.04 * np.ones((1, 3))
    prob["height"] = HEIGHT
    if shape == "circular":
        prob["outer_diameter_in"] = 10.0 * np.ones(3)
    else:
        prob["side_length_a_in"] = 10.0 * np.ones(3)
        prob["side_length_b_in"] = 7.0 * np.ones(3)
    prob["layer_materials"] = ["steel"]
    prob["E_mat"] = 2e11 * np.ones((1, 3))
    prob["G_mat"] = 8e10 * np.ones((1, 3))
    prob["sigma_y_mat"] = np.array([3.5e8])
    prob["sigma_ult_mat"] = 4.5e8 * np.ones((1, 3))
    prob["wohler_exp_mat"] = np.array([10.0])
    prob["wohler_A_mat"] = np.array([10.0])
    prob["rho_mat"] = np.array([7850.0])
    prob["rho_water"] = 1025.0
    prob["unit_cost_mat"] = np.array([1.0])
    prob["outfitting_factor_in"] = 1.0
    prob["material_names"] = ["steel"]
    prob["painting_cost_rate"] = 10.0
    prob["labor_cost_rate"] = 2.0
    prob["joint1"] = np.array([0.0, 0.0, -HEIGHT])
    prob["joint2"] = np.array([0.0, 0.0, 0.0])
    prob["s_ghost1"] = s_ghost1
    prob["s_ghost2"] = s_ghost2
    prob.run_model()
    return prob


@pytest.mark.parametrize("shape", ["circular", "rectangular"])
def test_shell_mass_is_trimmed_to_clear_length(shape):
    prob = run_member(shape, S_GHOST1, S_GHOST2)
    clear_length = (S_GHOST2 - S_GHOST1) * HEIGHT
    # Prismatic member without stiffeners: shell mass = mass per metre * clear length
    mass_per_m = prob["mass_den"][0]
    assert prob["shell_mass"][0] == pytest.approx(mass_per_m * clear_length, rel=1e-6)


@pytest.mark.parametrize("shape", ["circular", "rectangular"])
def test_shell_cg_lies_in_clear_span(shape):
    prob = run_member(shape, S_GHOST1, S_GHOST2)
    # shell_z_cg is measured from the member base
    z_clear_mid = 0.5 * (S_GHOST1 + S_GHOST2) * HEIGHT
    assert prob["shell_z_cg"][0] == pytest.approx(z_clear_mid, abs=1e-6)
