"""The EXFOR FLAG of each point, and what the flags mean.

- 10277005 (Lambropoulos et al., n + 92Mo elastic, 0.3-1.5 MeV): 1040 rows over many
  energies with FLAG 1, 2, 3, and BIB FLAG "(1.) Measurement 1. (2.) Measurement 2.
  (3.) Measurement 3.": the same angle can be measured more than once, and the flag
  says which run a point is from. It must follow each point through the split by
  energy and the sort by angle.
- 10277003: the angle-integrated elastic cross section of the same entry, also flagged
  (EnergyDistribution).
- 10846003 (n + 209Bi elastic): FLAG with blank rows (NaN).
"""

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.db import __EXFOR_DB__
from exfor_tools.distribution import AngularDistribution, EnergyDistribution
from exfor_tools.parsing import parse_flag
from exfor_tools.reaction import Reaction

N = (1, 0)
NOTES = {1.0: "Measurement 1.", 2.0: "Measurement 2.", 3.0: "Measurement 3."}


def _rows(entry, subentry, *labels):
    data_sets = __EXFOR_DB__.retrieve(ENTRY=entry)[entry].getDataSets()
    ds = next(d for k, d in data_sets.items() if k[1] == subentry)
    idx = [ds.labels.index(label) for label in labels]
    return [tuple(np.nan if r[i] is None else r[i] for i in idx) for r in ds.data], ds


def _angular(entry, subentry, target):
    e = ExforEntry(
        entry,
        Reaction(target=target, projectile=N, process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs={"filter_lab_angle": False, "min_num_pts": 4},
        parsing_kwargs={"statistical_err_labels": [], "systematic_err_labels": []},
    )
    return [m for m in e.measurements if m.subentry == subentry]


@pytest.fixture(scope="module")
def lambropoulos():
    return _angular("10277", "10277005", (92, 42))


def test_flag_follows_points(lambropoulos):
    rows, _ = _rows("10277", "10277005", "EN", "ANG", "DATA", "FLAG")
    assert sum(m.rows for m in lambropoulos) == len(rows)
    for m in lambropoulos:
        assert m.flag.shape == m.x.shape
        expected = sorted(
            (a, d * 1e-3, f) for e, a, d, f in rows if e * 1e-3 == pytest.approx(m.Einc)
        )
        got = sorted(zip(m.x, m.y, m.flag))
        assert np.allclose(np.array(got), np.array(expected))


def test_repeated_angles_keep_their_runs(lambropoulos):
    repeated = 0
    for m in lambropoulos:
        for angle in np.unique(m.x):
            at = m.flag[m.x == angle]
            if at.size > 1:
                repeated += 1
                assert len(set(at)) == at.size  # one point per run at this angle
    assert repeated > 0


def test_flag_notes(lambropoulos):
    for m in lambropoulos:
        assert m.flag_notes == NOTES


def test_dataframe_round_trip(lambropoulos):
    m = lambropoulos[0]
    frame = m.to_dataframe()
    record = frame.to_dict(orient="records")[0]
    assert record["data"]["flag"] == [float(f) for f in m.flag]
    assert record["flag_notes"] == {
        "1": "Measurement 1.",
        "2": "Measurement 2.",
        "3": "Measurement 3.",
    }
    (back,) = AngularDistribution.from_dataframe(frame)
    assert np.array_equal(back.flag, m.flag) and back.flag_notes == NOTES


def test_no_flag_column_no_flag():
    (m,) = _angular("10391", "10391002", (90, 40))
    assert m.flag is None and m.flag_notes == {}
    record = m.to_dataframe().to_dict(orient="records")[0]
    assert "flag" not in record["data"] and "flag_notes" not in record


def test_blank_flags_are_nan():
    rows, ds = _rows("10846", "10846003", "FLAG")
    flag = parse_flag(ds)
    blank = np.array([np.isnan(f) for (f,) in rows])
    assert blank.any() and not blank.all()
    assert np.array_equal(np.isnan(flag), blank)
    ms = _angular("10846", "10846003", (209, 83))
    record = ms[0].to_dataframe().to_dict(orient="records")[0]
    assert [f is None for f in record["data"]["flag"]] == list(np.isnan(ms[0].flag))


def test_energy_distribution_flag():
    e = ExforEntry(
        "10277",
        Reaction(target=(92, 42), projectile=N, process="EL"),
        "XS",
        parsing_kwargs={"statistical_err_labels": [], "systematic_err_labels": []},
    )
    (m,) = [m for m in e.measurements if m.subentry == "10277003"]
    rows, _ = _rows("10277", "10277003", "EN", "DATA", "FLAG")
    assert np.allclose(
        np.array(sorted(zip(m.x, m.y, m.flag))),
        np.array(sorted((en * 1e-3, d, f) for en, d, f in rows)),
    )
    assert m.flag_notes == NOTES
    (back,) = EnergyDistribution.from_dataframe(m.to_dataframe())
    assert np.array_equal(back.flag, m.flag)


def test_direct_construction_sorts_every_per_point_array():
    m = AngularDistribution(
        10.0,
        0.0,
        "MeV",
        0.0,
        0.0,
        "MeV",
        "X0001002",
        "dXS/dA",
        "CM-degrees",
        "barns/ster",
        np.array([30.0, 10.0, 20.0]),
        np.zeros(3),
        np.array([3.0, 1.0, 2.0]),
        np.array([0.3, 0.1, 0.2]),
        0.0,
        0.0,
        {"ERR-S": np.array([0.03, 0.01, 0.02])},
        flag=np.array([3.0, 1.0, 2.0]),
    )
    assert np.array_equal(m.x, [10, 20, 30])
    for a in (m.y, m.statistical_err * 10, m.other_fields["ERR-S"] * 100, m.flag):
        assert np.allclose(a, [1, 2, 3])


def test_flag_out_of_step_with_points_is_an_error(lambropoulos):
    m = lambropoulos[0]
    m.x, m.y, m.statistical_err = m.x[1:], m.y[1:], m.statistical_err[1:]
    with pytest.raises(ValueError, match="flags for"):
        m.to_dataframe()


def test_flag_notes_failure_fails_only_that_subentry(monkeypatch):
    import exfor_tools.exfor_entry as ee

    def broken(entry_data, subentry):
        raise ValueError("unexpected BIB FLAG layout")

    monkeypatch.setattr(ee, "extract_flag_notes", broken)
    e = _entry_10277()
    assert "unexpected BIB FLAG layout" in str(e.failed_parses_by_subentry["10277005"])
    assert not [m for m in e.measurements if m.subentry == "10277005"]


def test_two_flag_columns_are_an_error():
    class Table:
        labels = ["ANG", "DATA", "FLAG", "FLAG"]
        units = ["ADEG", "MB/SR", "NO-DIM", "NO-DIM"]
        data = [[10.0, 1.0, 1.0, 2.0]]

    with pytest.raises(ValueError, match="at most one FLAG column"):
        parse_flag(Table())


def test_flag_notes_without_leading_punctuation():
    from exfor_tools.exfor_entry import extract_flag_notes

    notes = extract_flag_notes(
        __EXFOR_DB__.retrieve(ENTRY="O0124")["O0124"], "O0124002"
    )
    assert notes and not any(v[:1] in ".,:;- " for v in notes.values())


def test_flag_is_a_reserved_parsing_kwarg():
    with pytest.raises(ValueError, match="flag"):
        ExforEntry(
            "10277",
            Reaction(target=(92, 42), projectile=N, process="EL"),
            "dXS/dA",
            parsing_kwargs={"flag": None},
        )


def _entry_10277():
    return ExforEntry(
        "10277",
        Reaction(target=(92, 42), projectile=N, process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs={"filter_lab_angle": False, "min_num_pts": 4},
        parsing_kwargs={"statistical_err_labels": [], "systematic_err_labels": []},
    )
