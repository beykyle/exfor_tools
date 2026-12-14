"""The frame of a differential data set's values, as EXFOR codes it.

EXFOR codes the frame of the values (``DATA`` lab, ``DATA-CM`` centre of mass)
independently of the frame of the angles (``ANG`` / ``ANG-CM``). An absolute
cross section in the laboratory frame needs the solid-angle Jacobian, not only an
angle conversion, to become a CM cross section, so the parser records the value
frame on every measurement (``y_frame``, ``y_label``).

- 21153002: n + 12C elastic at 14.6 MeV, ``DATA`` in MB/SR with lab ``ANG``.
  (This was 22075177 until the X4-2023-12-31 database bundled with x4i3 1.2.6,
  which leaves entry 22075 out of its index: the index was apparently built with the
  pre-1.2.6 row slicing, which read the record number after a wrapped row in
  22075199 into the data ("5.14E-32", BrokenNumberError).)
- 10391002: n + 90Zr elastic, ``DATA-CM`` in MB/SR with ``ANG-CM``.
- O0788014: p + 116Sn elastic as a ratio to Rutherford, ``DATA`` NO-DIM with
  ``ANG-CM`` (coded lab, frame invariant).
- 10263004: n + natSi elastic, ``DATA-CM`` with lab ``ANG``.
- 10685003: n + 12C elastic, pointer variants ``DATA-CM 1`` / ``DATA-CM 2`` (two
  runs in one table): the label is read without the pointer.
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
        ("21153", "21153002", (12, 6), N, "dXS/dA", "LAB", "DATA", "LAB-degrees"),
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
    """Recording the frame does not touch the values (21153002: 465 mb/sr at 16 deg lab)."""
    (m,) = _measurements("21153", "21153002", (12, 6), N, "dXS/dA")
    assert m.y_units.lower() in ("b/sr", "barns/ster")
    i = list(m.x).index(16.0)
    assert m.y[i] == pytest.approx(0.465)


def test_parse_value_frame_needs_one_value_column():
    class NoData:
        labels = ["ANG", "EN"]
        units = ["ADEG", "MEV"]
        data = []

        def numrows(self):
            return 0

    with pytest.raises(Exception):
        parse_value_frame(NoData())


def test_value_frame_pointer_variant():
    """10685003: columns ``DATA-CM`` with pointers 1 and 2; both sets are CM (label
    without the pointer) and keep their own values at 21.6 deg, 4.078 MeV: pointer 1
    (with DATA-ERR) 362.4 mb/sr, pointer 2 (no error column) 368.1 mb/sr."""
    ms = _measurements("10685", "10685003", (12, 6), N, "dXS/dA")
    for m in ms:
        assert (m.y_frame, m.y_label) == ("CM", "DATA-CM")
        assert m.x_units == "CM-degrees"
    at = {
        tuple(m.other_fields): m.y[list(m.x).index(21.6)]
        for m in ms
        if m.Einc == pytest.approx(4.078)
    }
    assert at == {("DATA-ERR",): pytest.approx(0.3624), (): pytest.approx(0.3681)}


class _Table:
    """A minimal x4i3-like data set: one angle column and one value column."""

    def __init__(self, label, units="MB/SR"):
        self.labels = ["ANG", label]
        self.units = ["ADEG", units]
        self.data = [[10.0, 1.0], [20.0, 0.5]]

    def numrows(self):
        return len(self.data)

    def numcols(self):
        return len(self.labels)


@pytest.mark.parametrize(
    "label,frame",
    [("DATA-APRX", "LAB"), ("DATA-MEAN", "LAB"), ("DATA-CM", "CM"), ("DATA", "LAB")],
)
def test_parse_value_frame_variant_labels(label, frame):
    """The -MEAN / -APRX variants are lab-coded values unless the label ends in -CM."""
    assert parse_value_frame(_Table(label)) == (frame, label)


def test_value_frame_two_value_columns_fail_loudly():
    """10807016 (n + 150Nd elastic) tabulates DATA and DATA-APRX side by side: the only
    -APRX elastic DA table in EXFOR 2025. Two value columns are not guessed between;
    the subentry lands in failed_parses."""
    reaction = Reaction(target=(150, 60), projectile=N, process="EL")
    e = ExforEntry(
        "10807",
        reaction,
        quantity="dXS/dA",
        filter_kwargs={"filter_lab_angle": False, "allow_cos": True},
    )
    assert not [m for m in e.measurements if str(m.subentry) == "10807016"]
    assert "found 2" in str(e.failed_parses_by_subentry["10807016"])
