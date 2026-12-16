"""curate.remove_duplicates drops a dXS/dA set only when it duplicates a dXS/dRuth set.

O0889 (p + 40Ar elastic): O0889002 is a one-angle ratio to Rutherford over 244
energies (an excitation function); O0889003 holds 79 absolute angular distributions.
v1.4 dropped every dXS/dA set at an energy where the entry had any dXS/dRuth point:
21 of the 79, though none of them repeats the excitation function's data.
"""

import warnings

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.curate import duplicate_reason, remove_duplicates, rutherford
from exfor_tools.reaction import Reaction

KW = dict(elastic_only=True, filter_kwargs={"filter_lab_angle": False})
P_AR40 = Reaction(target=(40, 18), projectile=(1, 1), process="EL")


def _o0889():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = ExforEntry("O0889", P_AR40, "dXS/dA", **KW)
        ppr = ExforEntry("O0889", P_AR40, "dXS/dRuth", **KW)
    return pp, ppr


def test_o0889_excitation_function_does_not_remove_angular_distributions():
    pp, ppr = _o0889()
    assert len(pp.measurements) == 79
    assert {m.subentry for m in ppr.measurements} == {"O0889002"}
    # the old rule would have removed the sets at the excitation function's energies
    E_ratio = [r.Einc for r in ppr.measurements]
    assert sum(m.Einc in E_ratio for m in pp.measurements) == 21
    removed = []
    entries_ppr, entries_pp = remove_duplicates(
        40, 18, {"O0889": ppr}, {"O0889": pp}, removed=removed
    )
    assert removed == []
    assert len(entries_pp["O0889"].measurements) == 79


def test_a_real_duplicate_is_removed_and_reported():
    # the same data as a ratio to Rutherford: an O0889003 set, divided by a
    # Rutherford-shaped cross section, under another subentry number
    pp, _ = _o0889()
    m = max(pp.measurements, key=lambda m: m.rows)
    ratio = _copy(m, "O0889099", m.y * np.sin(np.radians(m.x) / 2) ** 4 / 1.7)
    ppr = _entry_with([ratio])
    removed = []
    with pytest.warns(UserWarning, match="removed 1 of 79"):
        remove_duplicates(40, 18, {"O0889": ppr}, {"O0889": pp}, removed=removed)
    assert len(pp.measurements) == 78
    (r,) = removed
    assert r["subentry"] == "O0889003" and r["duplicate_of"] == "O0889099"
    assert r["Einc"] == m.Einc and "Rutherford" in r["reason"]


def test_same_energy_and_angles_but_other_values_is_not_a_duplicate():
    pp, _ = _o0889()
    m = max(pp.measurements, key=lambda m: m.rows)
    noise = 1 + 0.5 * np.cos(np.arange(m.rows))
    ratio = _copy(m, "O0889099", m.y * np.sin(np.radians(m.x) / 2) ** 4 * noise)
    assert duplicate_reason(m, ratio) is None


def test_same_subentry_same_angles_is_a_duplicate():
    pp, _ = _o0889()
    m = pp.measurements[0]
    assert "same subentry" in duplicate_reason(m, _copy(m, m.subentry, m.y))
    other_angles = _copy(m, m.subentry, m.y)
    other_angles.x = m.x + 1.0
    assert duplicate_reason(m, other_angles) is None


def _copy(m, subentry, y):
    import copy

    c = copy.copy(m)
    c.subentry = subentry
    c.y = np.asarray(y, dtype=float)
    c.x = m.x.copy()
    return c


def _entry_with(measurements):
    class _Entry:
        pass

    e = _Entry()
    e.measurements = list(measurements)
    return e


def test_two_point_duplicate_found_through_the_rutherford_cross_section():
    # D0572 (p + 2H): D0572002 (absolute) and D0572003 (ratio) give the same two
    # laboratory angles at 8 energies; absolute / ratio is the Rutherford cross
    # section (lab frame, with the solid-angle Jacobian), so they are duplicates
    rx = Reaction(target=(2, 1), projectile=(1, 1), process="EL")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pp = ExforEntry("D0572", rx, "dXS/dA", **KW)
        ppr = ExforEntry("D0572", rx, "dXS/dRuth", **KW)
    assert len(pp.measurements) == 8 and all(m.rows == 2 for m in pp.measurements)
    for m, r in zip(pp.measurements, ppr.measurements):
        assert "is the Rutherford cross section" in duplicate_reason(m, r, rx)
        # without the reaction, two points are too few to compare shapes
        assert duplicate_reason(m, r) is None
    removed = []
    with pytest.warns(UserWarning, match="removed 8 of 8"):
        _, entries_pp = remove_duplicates(
            2, 1, {"D0572": ppr}, {"D0572": pp}, removed=removed
        )
    assert "D0572" not in entries_pp and len(removed) == 8


def test_rutherford_cm_value():
    # p + 208Pb at 10 MeV lab, 90 deg CM: (Z1 Z2 e^2 / 4 E_cm)^2 / sin^4(45 deg)
    E_cm = 10 * 208 / 209
    a = 82 * 1.439964 / (4 * E_cm)
    expected = 0.01 * a**2 / np.sin(np.radians(45)) ** 4
    assert np.isclose(rutherford([90.0], "CM", 10.0, (1, 1), (208, 82))[0], expected)
