"""Angle-integrated cross sections: inverse kinematics, coupled reaction codings, per-nucleon energies and compound
targets.

- E2174 (K. Tanaka et al., PRL 104, 062701 (2010)): 1-H-1(6-C-19,NON),SIG at 40 MeV/u, energy in MEV/A.
- E2794 (Moriguchi et al., PRC 110, 014607 (2024)): 17F + p sigma_R, coded as a coupled reaction
  ((1-H-1(9-F-17,NON),SIG)=(9-F-17(P,NON),SIG)), energies in MEV/A, ERR-S and ERR-SYS in MB.
- O1011 (de Vismes et al., NPA 706, 295 (2002)): 1-H-1(11-NA-27,NON),SIG, EN the total beam energy in MEV, returned
  per nucleon (41.7 MEV/A).
- 22281016, C2768002: combinations relating sums, not coupled codings of one data set; no member may match.
- 10377008: 14-SI-OXI(N,TOT),SIG, a SiO2 sample, must not match natural Si; 13569009 (Finlay, natSi) must.
"""

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.db import __EXFOR_DB__
from exfor_tools.parsing import parse_inc_energy
from exfor_tools.reaction import (
    Reaction,
    candidate_reactions,
    get_exfor_projectile_symbol,
    get_exfor_reaction_query,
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


def test_total_beam_energy_is_returned_per_nucleon():
    _require("O1011")
    reaction = Reaction(target=(1, 1), projectile=(27, 11), process="NON")
    entry = ExforEntry("O1011", reaction, quantity="XS")
    (m,) = [m for m in entry.measurements if m.subentry == "O1011020"]
    assert m.x_units == "MEV/A"
    np.testing.assert_allclose(
        m.x, [1125.9 / 27], rtol=1e-12
    )  # EN = 1125.9 MeV total, 41.7 MeV/u
    # Einc_range is a per-nucleon window in inverse kinematics
    windowed = ExforEntry("O1011", reaction, quantity="XS", Einc_range=(40.0, 45.0))
    assert "O1011020" in {m.subentry for m in windowed.measurements}


@pytest.mark.parametrize(
    "entry,subentry",
    [
        (
            "22281",
            "22281016",
        ),  # (87Sr(n,X)86mRb)=((n,n+p)+(n,d)): a sum, not the (n,d) cross section
        ("C2768", "C2768002"),  # ((R1)+(R2))=((R3)+(R4)): sums on both sides
    ],
)
def test_mixed_combinations_are_not_coupled(entry, subentry):
    ds = _data_set(entry, subentry)
    assert candidate_reactions(ds) == []


def test_mixed_sum_does_not_match_a_member():
    ds = _data_set("22281", "22281016")
    assert not is_match(
        Reaction(target=(87, 38), projectile=(1, 0), product=(2, 1), residual=(86, 37)),
        ds,
    )
    ds = _data_set("C2768", "C2768002")
    assert not is_match(
        Reaction(
            target=(100, 42), projectile=(4, 2), product=(1, 0), residual=(103, 44)
        ),
        ds,
    )


def test_products_use_the_exfor_index_symbols():
    assert (
        get_exfor_reaction_query(
            Reaction(target=(208, 82), projectile=(1, 1), product=(3, 2))
        )
        == "P,HE3"
    )
    assert (
        get_exfor_reaction_query(
            Reaction(target=(208, 82), projectile=(1, 1), product=(1, 0))
        )
        == "P,N"
    )


class _Particle:
    def __init__(self, A, Z):
        self.A, self.Z = A, Z

    def getA(self):
        return self.A

    def getZ(self):
        return self.Z


class _X4Reaction:
    def __init__(self, targ, proj):
        self.targ, self.proj = _Particle(*targ), _Particle(*proj)


class _DataSet:
    """Just enough of an x4i3 data set for the incident-energy parser."""

    def __init__(self, labels, units, rows, targ=(1, 1), proj=(27, 11)):
        self.labels, self.units, self.data = labels, units, rows
        self.reaction = [_X4Reaction(targ, proj)]

    def numcols(self):
        return len(self.labels)

    def numrows(self):
        return len(self.data)


def test_per_nucleon_energy_bounds_and_errors():
    # EN-MIN/EN-MAX: midpoint and half-width
    e, err, u = parse_inc_energy(
        _DataSet(
            ["EN-MIN", "EN-MAX", "DATA"], ["MEV/A", "MEV/A", "MB"], [[40.0, 44.0, 1.0]]
        )
    )
    assert u == "MEV/A"
    np.testing.assert_allclose(e, [42.0])
    np.testing.assert_allclose(err, [2.0])
    # PER-CENT error
    e, err, u = parse_inc_energy(
        _DataSet(
            ["EN", "EN-ERR", "DATA"], ["MEV/A", "PER-CENT", "MB"], [[50.0, 2.0, 1.0]]
        )
    )
    np.testing.assert_allclose(err, [1.0])
    # full-width resolution in total MeV: halved and divided by the projectile's mass number
    e, err, u = parse_inc_energy(
        _DataSet(["EN", "EN-RSL", "DATA"], ["MEV/A", "MEV", "MB"], [[50.0, 5.4, 1.0]])
    )
    np.testing.assert_allclose(err, [2.7 / 27])
    # EN preferred over EN-APRX; two other candidates is an error
    e, _, _ = parse_inc_energy(
        _DataSet(
            ["EN-APRX", "EN", "DATA"], ["MEV/A", "MEV/A", "MB"], [[49.0, 50.0, 1.0]]
        )
    )
    np.testing.assert_allclose(e, [50.0])
    with pytest.raises(ValueError):
        parse_inc_energy(
            _DataSet(
                ["EN-APRX", "EN-MEAN", "DATA"],
                ["MEV/A", "MEV/A", "MB"],
                [[49.0, 50.0, 1.0]],
            )
        )


def test_compound_target_does_not_match_the_element():
    natsi = Reaction(target=(0, 14), projectile=(1, 0), process="TOT")
    assert not is_match(natsi, _data_set("10377", "10377008"))
    assert is_match(natsi, _data_set("13569", "13569009"))


@pytest.mark.parametrize(
    "targ,proj,expected_units,expected",
    [
        (
            (16, 8),
            (28, 14),
            "MeV",
            280.0,
        ),  # heavy ion on a heavier-than-He target: ordinary, unchanged
        ((0, 3), (7, 3), "MeV", 280.0),  # 7Li on natural Li: not inverse kinematics
        ((1, 1), (2, 1), "MEV/A", 140.0),  # d on H
        ((1, 1), (4, 2), "MEV/A", 70.0),  # alpha on H
        ((0, 1), (4, 2), "MEV/A", 70.0),  # alpha on natural H
        ((4, 2), (12, 6), "MEV/A", 280.0 / 12),  # 12C on 4He
    ],
)
def test_inverse_kinematics_only_on_h_and_he_targets(
    targ, proj, expected_units, expected
):
    ds = _DataSet(["EN", "DATA"], ["MEV", "MB"], [[280.0, 1.0]], targ=targ, proj=proj)
    e, _, u = parse_inc_energy(ds)
    assert u == expected_units
    np.testing.assert_allclose(e, [expected])
