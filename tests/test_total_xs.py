"""Neutron total cross sections as elm_predict's sigma_tot figures read them.

elm_predict/exfor_total.py reads every (N,TOT) SIG subentry with EN in MeV (eV, keV
converted), DATA in b (mb converted) and the first of ERR-S, DATA-ERR, ERR-T as the
uncertainty (per-cent relative to the value). The same numbers come from ExforEntry
with ``statistical_err_preference``.

- 10136004: 40Ca, EN in KEV, DATA, ERR-S and ERR-T in B. Without a preference the two
  error columns are ambiguous and the subentry fails to parse.
- 11355 (natSn): its 001 subentry has no TITLE; ``BIB.meta()`` fills it with None,
  after which x4i3 cannot repr the subentry, and the whole entry used to fail in
  extract_err_analysis ("'NoneType' object has no attribute 'total_len'").
"""

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.db import __EXFOR_DB__
from exfor_tools.exfor_entry import extract_err_analysis
from exfor_tools.reaction import Reaction

PREFERENCE = {
    "statistical_err_preference": ["ERR-S", "DATA-ERR", "ERR-T"],
    "systematic_err_labels": [],
}


def _total(entry, target, **kwargs):
    return ExforEntry(
        entry, Reaction(target=target, projectile=(1, 0), process="TOT"), "XS", **kwargs
    )


def _raw(entry, subentry):
    data_sets = __EXFOR_DB__.retrieve(ENTRY=entry)[entry].getDataSets()
    ds = next(d for k, d in data_sets.items() if k[1] == subentry)
    return {lab: np.array([r[i] for r in ds.data]) for i, lab in enumerate(ds.labels)}


def test_error_columns_ambiguous_without_preference():
    e = _total("10136", (40, 20))
    assert "Ambiguous" in str(e.failed_parses_by_subentry["10136004"])


def test_preference_takes_the_first_column_present():
    e = _total("10136", (40, 20), parsing_kwargs=PREFERENCE)
    (m,) = [m for m in e.measurements if m.subentry == "10136004"]
    raw = _raw("10136", "10136004")
    order = np.argsort(raw["EN"], kind="stable")
    assert m.x_units == "MeV" and m.y_units == "barns"
    assert np.allclose(m.x, raw["EN"][order] * 1e-3)
    assert np.allclose(m.y, raw["DATA"][order])
    assert np.allclose(m.statistical_err, raw["ERR-S"][order])


def test_entry_without_title_parses():
    e = _total("11355", (0, 50), parsing_kwargs=PREFERENCE)
    assert {m.subentry for m in e.measurements} >= {"11355003", "11355004"}


def test_err_analysis_is_the_field():
    entry = __EXFOR_DB__.retrieve(ENTRY="10685")["10685"]
    # 10685001 has no ERR-ANALYS; its HISTORY says "ERR-ANALYS moved to subentry 2."
    assert extract_err_analysis(entry["10685001"]) == ""
    assert extract_err_analysis(entry["10685002"]).startswith(
        "ERR-ANALYS (ERR-T) Total uncertainty includes uncertainties due"
    )


def test_preference_matching_no_column_gives_nan():
    # 10136004 has ERR-S and ERR-T; asking only for DATA-ERR finds neither
    with pytest.warns(UserWarning, match="none of"):
        e = _total(
            "10136",
            (40, 20),
            parsing_kwargs={
                "statistical_err_preference": ["DATA-ERR"],
                "systematic_err_labels": [],
            },
        )
    (m,) = [m for m in e.measurements if m.subentry == "10136004"]
    assert np.all(np.isnan(m.statistical_err))


def test_bibtex_without_title_has_no_title_field():
    e = _total("11355", (0, 50), parsing_kwargs=PREFERENCE)
    assert "title" not in e.bibtex()
