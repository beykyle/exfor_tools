"""Error columns stay attached to their labels.

- 22847002: n + 12C elastic at 96 MeV (Klug et al.). Its error columns are, in order,
  ERR-2, ERR-3 (PER-CENT), ASSUM1-ERR (MB: the error of an assumed integrated cross
  section, not of the MB/SR data), ERR-T (MB/SR), ERR-S (PER-CENT), ERR-1 (MB/SR).
  ASSUM1-ERR cannot be read in the data's units. It used to be dropped without its
  label, which shifted every later label onto the next column: "ERR-T" held ERR-S, and
  a parse asking for ERR-T as the statistical error got ERR-S.
- C1150002: p + 36Ar elastic in inverse kinematics with no error column at all; it used
  to fail ("could not broadcast") unless parsed with vocal=True. It now parses with NaN
  errors (unknown, not zero): the caller excludes it or supplies an error rule.
"""

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.db import __EXFOR_DB__
from exfor_tools.parsing import parse_energy_dependent_xs
from exfor_tools.reaction import Reaction


def _data_set(entry, subentry):
    data_sets = __EXFOR_DB__.retrieve(ENTRY=entry)[entry].getDataSets()
    return next(d for k, d in data_sets.items() if k[1] == subentry)


def _raw_column(data_set, label):
    i = data_set.labels.index(label)
    return np.array(
        [np.nan if r[i] is None else r[i] for r in data_set.data]
    )  # blank: NaN (unknown), as parsed


def _klug(**parsing_kwargs):
    e = ExforEntry(
        "22847",
        Reaction(target=(12, 6), projectile=(1, 0), process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs={"filter_lab_angle": False, "min_num_pts": 5},
        parsing_kwargs=parsing_kwargs,
    )
    (m,) = [m for m in e.measurements if m.subentry == "22847002"]
    return m


def test_error_labels_match_their_columns():
    m = _klug(statistical_err_labels=["ERR-T"], systematic_err_labels=[])
    ds = _data_set("22847", "22847002")
    order = np.argsort(_raw_column(ds, "ANG-CM"))
    mb_sr = 1e-3  # MB/SR in barns/ster
    assert list(m.other_fields) == ["ERR-2", "ERR-3", "ERR-T", "ERR-S", "ERR-1"]
    for label in ("ERR-T", "ERR-1"):  # absolute columns: read as given
        assert np.allclose(
            m.other_fields[label], _raw_column(ds, label)[order] * mb_sr, equal_nan=True
        )
    for label in ("ERR-2", "ERR-3", "ERR-S"):  # per-cent of the value
        assert np.allclose(
            m.other_fields[label],
            _raw_column(ds, label)[order] / 100 * m.y,
            equal_nan=True,
        )
    assert np.allclose(m.statistical_err, m.other_fields["ERR-T"], equal_nan=True)


def test_no_error_column_parses():
    e = ExforEntry(
        "C1150",
        Reaction(target=(1, 1), projectile=(36, 18), process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs={"filter_lab_angle": False},
    )
    assert not e.failed_parses_by_subentry
    (m,) = e.measurements
    assert m.subentry == "C1150002" and m.rows == 23
    # no error column: the errors are unknown (NaN), not zero
    assert m.other_fields == {} and np.all(np.isnan(m.statistical_err))


def test_energy_path_refuses_unconvertible_error_column():
    # O1011002: sigma in MB with ERR-T in MB; asking for an error column in the wrong
    # units (MISC, MB, is convertible; EN is not an error of the data) must raise, not
    # return fewer columns than asked for
    ds = _data_set("O1011", "O1011002")
    xs, errs, units = parse_energy_dependent_xs(ds, data_error_columns=["ERR-T"])
    assert len(errs) == 1 and np.allclose(
        errs[0], np.array([r[2] for r in ds.data]) * 1e-3
    )
    with pytest.raises(ValueError, match="Cannot convert error column EN"):
        parse_energy_dependent_xs(ds, data_error_columns=["EN"])


def test_unconvertible_column_warns():
    with pytest.warns(UserWarning, match="ASSUM1-ERR"):
        _klug(statistical_err_labels=["ERR-T"], systematic_err_labels=[])


def test_requested_unconvertible_column_is_an_error():
    e = ExforEntry(
        "22847",
        Reaction(target=(12, 6), projectile=(1, 0), process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs={"filter_lab_angle": False, "min_num_pts": 5},
        parsing_kwargs={
            "statistical_err_labels": ["ASSUM1-ERR"],
            "systematic_err_labels": [],
        },
    )
    assert "ASSUM1-ERR" in str(e.failed_parses_by_subentry["22847002"])


def test_energy_data_set_without_error_column_has_nan_errors():
    # 10639006: 120Sn total cross section, EN and DATA only
    e = ExforEntry(
        "10639", Reaction(target=(120, 50), projectile=(1, 0), process="TOT"), "XS"
    )
    (m,) = [m for m in e.measurements if m.subentry == "10639006"]
    assert m.other_fields == {} and m.rows == 227
    assert np.all(np.isnan(m.statistical_err))
