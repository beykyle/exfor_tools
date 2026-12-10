"""The frame of a differential data set's values, as EXFOR codes it.

EXFOR codes the frame of the values (``DATA`` lab, ``DATA-CM`` centre of mass)
independently of the frame of the angles (``ANG`` / ``ANG-CM``). An absolute
cross section in the laboratory frame needs the solid-angle Jacobian, not only an
angle conversion, to become a CM cross section, so the parser records the value
frame on every measurement (``y_frame``, ``y_label``).

- 22075177: n + 12C elastic at 14.1 MeV, ``DATA`` in B/SR with lab ``ANG``
  ("in LAB system").
- 10391002: n + 90Zr elastic, ``DATA-CM`` in MB/SR with ``ANG-CM``.
- O0788014: p + 116Sn elastic as a ratio to Rutherford, ``DATA`` NO-DIM with
  ``ANG-CM`` (coded lab, frame invariant).
- 10263004: n + natSi elastic, ``DATA-CM`` with lab ``ANG``.
"""

import pytest

from exfor_tools import ExforEntry, parse_value_frame
from exfor_tools.reaction import Reaction

N, P = (1, 0), (1, 1)


def _measurements(entry, subentry, target, projectile, quantity):
    reaction = Reaction(target=target, projectile=projectile, process="EL")
    e = ExforEntry(
        entry,
        reaction,
        quantity=quantity,
        filter_kwargs={"filter_lab_angle": False, "allow_cos": True},
    )
    ms = [m for m in e.measurements if str(m.subentry) == subentry]
    assert ms, (subentry, e.failed_parses)
    return ms


@pytest.mark.parametrize(
    "entry,subentry,target,projectile,quantity,frame,label,x_units",
    [
        ("22075", "22075177", (12, 6), N, "dXS/dA", "LAB", "DATA", "LAB-degrees"),
        ("10391", "10391002", (90, 40), N, "dXS/dA", "CM", "DATA-CM", "CM-degrees"),
        ("O0788", "O0788014", (116, 50), P, "dXS/dRuth", "LAB", "DATA", "CM-degrees"),
        ("10263", "10263004", (0, 14), N, "dXS/dA", "CM", "DATA-CM", "LAB-degrees"),
    ],
)
def test_value_frame_recorded(
    entry, subentry, target, projectile, quantity, frame, label, x_units
):
    for m in _measurements(entry, subentry, target, projectile, quantity):
        assert (m.y_frame, m.y_label) == (frame, label)
        assert m.x_units == x_units


def test_value_frame_lab_values_unchanged():
    """Recording the frame does not touch the values (22075177: 0.662 b/sr at 15 deg lab)."""
    (m,) = _measurements("22075", "22075177", (12, 6), N, "dXS/dA")
    assert m.y_units.lower() in ("b/sr", "barns/ster")
    i = list(m.x).index(15.0)
    assert m.y[i] == pytest.approx(0.662)


def test_parse_value_frame_needs_one_value_column():
    class NoData:
        labels = ["ANG", "EN"]
        units = ["ADEG", "MEV"]
        data = []

        def numrows(self):
            return 0

    with pytest.raises(Exception):
        parse_value_frame(NoData())
