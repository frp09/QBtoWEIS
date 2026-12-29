import numpy as np
import pytest

from weis.aeroelasticse.openmdao_qblade import QBLADELoadCases


def clamped_ocean():
    """A two-member monopile as the writer assembles it: transition piece and clamp at the mudline."""
    ocean = {"NJoints": 3, "JointID": np.array([1, 2, 3]), "Jointxi": np.zeros(3), "Jointyi": np.zeros(3),
             "Jointzi": np.array([0.0, 20.0, 55.0]), "NSubMembers": 2, "MemID": np.array([1, 2]),
             "Jnt1ID": np.array([1, 2]), "Jnt2ID": np.array([2, 3]), "ElmID": np.array([1, 2]), "ElmDsc": np.ones(2),
             "MemberName": ["member_0", "member_1"], "NSubConstr": 2, "SubConstr_JntID": np.array([3, 1]),
             "SubConstr_Jnt2ID": np.array([0, 0]), "SubConstr_TP": np.array([1, 0]),
             "SubConstr_Ground": np.array([0, 1]), "SubConstr_Spring": np.array([0, 0])}
    for name in ("tX", "tY", "tZ", "rX", "rY", "rZ"):
        ocean[f"SubConstr_DoF_{name}"] = np.array([1, 1])
    for key in ("ElmRot", "HyCoID", "IsBuoy", "MaGrID", "FldArea"):
        ocean[key] = np.ones(2, dtype=int)
    for key in ("SubElemElemID", "SubElemMASSD", "SubElemEIx", "SubElemEIy", "SubElemEA", "SubElemGJ", "SubElemGA",
                "SubElemRGX", "SubElemRGY", "SubElemDIA", "SubElemKSX", "SubElemKSY", "SubElemDAMP", "SubElemSTRPIT",
                "SubElemXCM", "SubElemYCM", "SubElemXCE", "SubElemYCE", "SubElemXCS", "SubElemYCS"):
        ocean[key] = np.array([1, 2])
    return ocean


def test_add_soil_springs():
    z_k = np.array([-30.0, 0.0])
    # WISDEM column order: x, theta_x, y, theta_y, z, theta_z
    k = np.array([[10.0, 20.0, 11.0, 21.0, 30.0, 40.0], [1.0, 2.0, 1.1, 2.1, 3.0, 4.0]])
    inputs = {"soil_z_k": z_k, "soil_k": k, "monopile_z_full": np.array([0.0, 10.0, 20.0, 30.0, 50.0, 85.0]),
              "monopile_outer_diameter": np.array([10.0, 10.0, 10.0]), "monopile_wall_thickness": np.array([0.1, 0.1]),
              "monopile_E": np.array([2e11, 2e11]), "monopile_G": np.array([8e10, 8e10]),
              "monopile_rho": np.array([7850.0, 7850.0])}
    qb_vt = {"QBladeOcean": clamped_ocean()}
    QBLADELoadCases._add_soil_springs(None, qb_vt, inputs)
    ocean = qb_vt["QBladeOcean"]

    # existing joints and members keep their numbers, the buried pile is appended below the mudline
    assert list(ocean["Jointzi"]) == [0.0, 20.0, 55.0, -30.0, -20.0, -10.0]
    assert list(ocean["Jnt1ID"]) == [1, 2, 4, 5, 6] and list(ocean["Jnt2ID"]) == [2, 3, 5, 6, 1]
    assert list(ocean["HyCoID"][2:]) == [0, 0, 0] and list(ocean["IsBuoy"][2:]) == [0, 0, 0]
    assert ocean["NElements"].tolist() == [1, 2, 3] and list(ocean["ElmID"][2:]) == [3, 3, 3]

    # the clamp is gone, the transition piece stays; 5 DoF per node plus the vertical one at the base
    assert ocean["SubConstr_TP"][0] == 1 and ocean["SubConstr_JntID"][0] == 3
    assert ocean["NSubConstr"] == 1 + 4 * 5 + 1 == len(ocean["SpringStiffness"]) + 1
    assert list(ocean["SubConstr_Spring"][1:]) == list(range(1, 22))
    base = ocean["SubConstr_JntID"] == 4
    assert ocean["SpringStiffness"][:6] == [10.0, 11.0, 30.0, 20.0, 21.0, 40.0]  # x, y, z, rx, ry, rz
    assert base.sum() == 6 and (ocean["SubConstr_DoF_tZ"][1:].sum() == 1)
    mudline = ocean["SubConstr_JntID"] == 1
    assert ocean["SpringStiffness"][-5:] == [1.0, 1.1, 2.0, 2.1, 4.0] and mudline.sum() == 5
    # walls above the mudline may differ from the buried one; a tapered buried pile cannot be represented
    inputs["monopile_wall_thickness"] = np.array([0.1, 0.2])
    QBLADELoadCases._add_soil_springs(None, {"QBladeOcean": clamped_ocean()}, inputs)
    inputs["monopile_outer_diameter"] = np.array([10.0, 9.0, 9.0])
    with pytest.raises(ValueError, match="embedded length"):
        QBLADELoadCases._add_soil_springs(None, {"QBladeOcean": clamped_ocean()}, inputs)
