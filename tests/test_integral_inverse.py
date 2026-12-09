"""Angle-integrated cross sections: inverse kinematics, coupled reaction codings, per-nucleon energies and compound
targets.

- E2174 (K. Tanaka et al., PRL 104, 062701 (2010)): 1-H-1(6-C-19,NON),SIG at 40 MeV/u, energy in MEV/A.
- E2794 (Moriguchi et al., PRC 110, 014607 (2024)): 17F + p sigma_R, coded as a coupled reaction
  ((1-H-1(9-F-17,NON),SIG)=(9-F-17(P,NON),SIG)), energies in MEV/A, ERR-S and ERR-SYS in MB.
- O1011 (de Vismes et al., NPA 706, 295 (2002)): 1-H-1(11-NA-27,NON),SIG, EN the total beam energy in MEV.
- 10377008: 14-SI-OXI(N,TOT),SIG, a SiO2 sample, must not match natural Si; 13569009 (Finlay, natSi) must.
"""

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.db import __EXFOR_DB__
from exfor_tools.reaction import (
    Reaction,
    candidate_reactions,
    get_exfor_projectile_symbol,
    get_exfor_target_symbol,
    is_match,
    query_for_reaction,
)


def _require(entry):
    try:
        __EXFOR_DB__.retrieve(ENTRY=entry)[entry]
    except KeyError:
        pytest.skip(f"{entry} is not in this EXFOR database release")


def _data_set(entry, subentry):
    _require(entry)
    sets = __EXFOR_DB__.retrieve(ENTRY=entry)[entry].getDataSets()
    return next(ds for key, ds in sets.items() if key[1] == subentry)


def test_symbols():
    assert get_exfor_projectile_symbol(1, 1) == "P"
    assert get_exfor_projectile_symbol(17, 9) == "9-F-17"
    assert get_exfor_projectile_symbol(136, 54) == "54-XE-136"
    assert get_exfor_target_symbol(1, 1) == "H-1"
    assert get_exfor_target_symbol(0, 6) == "C-0"


def test_inverse_kinematics_query_and_parse():
    _require("E2174")
    reaction = Reaction(target=(1, 1), projectile=(19, 6), process="NON")
    assert "E2174" in query_for_reaction(reaction, "XS")
    entry = ExforEntry("E2174", reaction, quantity="XS")
    assert entry.failed_parses == {}
    (m,) = [m for m in entry.measurements if m.subentry == "E2174002"]
    assert m.x_units == "MEV/A"
    np.testing.assert_allclose(m.x, [40.0])
    np.testing.assert_allclose(m.y, [0.754])  # 754 mb


@pytest.mark.parametrize(
    "reaction",
    [
        Reaction(target=(1, 1), projectile=(17, 9), process="NON"),  # inverse coding
        Reaction(target=(17, 9), projectile=(1, 1), process="NON"),  # forward coding
    ],
)
def test_coupled_reaction_matches_either_coding(reaction):
    ds = _data_set("E2794", "E2794002")
    assert len(candidate_reactions(ds)) == 2
    assert is_match(reaction, ds)
    entry = ExforEntry("E2794", reaction, quantity="XS")
    assert entry.failed_parses == {}
    (m,) = [m for m in entry.measurements if m.subentry == "E2794002"]
    assert m.x_units == "MEV/A"
    np.testing.assert_allclose(m.x, [66.0, 97.0, 282.0, 461.0])
    np.testing.assert_allclose(m.y[:2], [0.3583, 0.3194])


def test_total_beam_energy_is_left_to_the_caller():
    _require("O1011")
    entry = ExforEntry(
        "O1011",
        Reaction(target=(1, 1), projectile=(27, 11), process="NON"),
        quantity="XS",
    )
    (m,) = [m for m in entry.measurements if m.subentry == "O1011020"]
    assert m.x_units.upper() == "MEV"
    np.testing.assert_allclose(m.x, [1125.9])  # 41.7 MeV/u x 27


def test_compound_target_does_not_match_the_element():
    natsi = Reaction(target=(0, 14), projectile=(1, 0), process="TOT")
    assert not is_match(natsi, _data_set("10377", "10377008"))
    assert is_match(natsi, _data_set("13569", "13569009"))
