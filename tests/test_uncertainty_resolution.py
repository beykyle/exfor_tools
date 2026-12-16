"""Per-point uncertainty and resolution of the angle and of the incident energy, and
unknown errors as NaN (never 0), on real subentries.

Headings and their meaning (EXFOR Dictionary 24): ANG-ERR "Angle error", ANG-ERR-D
"Digitizing error of angle", ANG-RSL "Angular resolution" (width not defined),
ANG-RSL-FW / ANG-RSL-HW (full / half width), COS-ERR, COS-ERR-D, COS-RSL (of the
cosine), EN-ERR, EN-ERR-DIG, EN-RSL "(Unspecified)", EN-RSL-FW, EN-RSL-HW.
"""

import warnings

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.db import __EXFOR_DB__
from exfor_tools.distribution import AngularDistribution, EnergyDistribution
from exfor_tools.parsing import (
    NO_SOURCE,
    POINT_UNCERTAINTY_FIELDS,
    UncertaintySource,
    count_common_columns,
    parse_angle,
    parse_angle_uncertainty,
    parse_energy_uncertainty,
    parse_inc_energy,
)
from exfor_tools.reaction import Reaction


def _ds(subentry, pointer=None):
    """(data set, number of COMMON columns) of a subentry."""
    entry = subentry[:5]
    entry_data = __EXFOR_DB__.retrieve(ENTRY=entry)[entry]
    for k, d in entry_data.getDataSets().items():
        if k[1] == subentry and (pointer is None or k[2] == pointer):
            return d, count_common_columns(entry_data, k[1], k[2])
    raise KeyError(subentry)


def _raw(data_set, label):
    i = data_set.labels.index(label)
    return np.array([np.nan if r[i] is None else r[i] for r in data_set.data])


#: one error column as the statistical error, none as systematic: these tests are about
#: the angle and energy, not the categorisation of the data errors
ERRS = {
    "statistical_err_preference": ["ERR-T", "DATA-ERR", "ERR-S", "DATA-ERR1"],
    "systematic_err_labels": [],
}


def _angular(subentry, quantity="dXS/dA", **parsing_kwargs):
    parsing_kwargs = parsing_kwargs or ERRS
    ds, n = _ds(subentry)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return AngularDistribution.parse_subentry(
            subentry,
            ds,
            quantity,
            parsing_kwargs=parsing_kwargs,
            elastic_only=True,
            n_common_columns=n,
        )


def _sorted_raw(subentry, label):
    """A raw column in the order of the parsed points (sorted by angle)."""
    ds, _ = _ds(subentry)
    return _raw(ds, label)[np.argsort(parse_angle(ds)[0], kind="stable")]


# ---- angle: each heading ---------------------------------------------------------------


def test_ang_err_data_column_lab():
    # 14742002: n + 27Al, ANG and ANG-ERR (ADEG) as DATA columns
    ds, n = _ds("14742002")
    a, src = parse_angle_uncertainty(ds, n)["angle_err"]
    assert np.array_equal(a, _raw(ds, "ANG-ERR"))
    assert (src.origin, src.labels, src.frame, src.units) == (
        "column",
        ("ANG-ERR",),
        "LAB",
        "degrees",
    )
    assert np.array_equal(parse_angle(ds)[1], a)  # x_err derives from it


def test_ang_err_common_cm():
    # 10306006: n + natSi, ANG-ERR = 2 deg in the subentry COMMON, angles ANG-CM
    (m,) = _angular("10306006")
    assert np.all(m.angle_err == 2.0) and np.all(m.x_err == 2.0)
    assert (
        m.uncertainty_sources["angle_err"].origin == "COMMON"
        and m.uncertainty_sources["angle_err"].frame == "CM"
    )
    assert m.uncertainty_sources["angle_err"].labels == ("ANG-ERR",)
    assert m.uncertainty_sources["angle_resolution"].origin == "none"
    assert np.all(np.isnan(m.angle_resolution))


def test_ang_err_d_is_an_uncertainty_not_in_x_err():
    # A0541002: p + 6Li, ANG-ERR-D (digitizing) = 0.3 deg in COMMON, nothing else
    ds, n = _ds("A0541002")
    a, src = parse_angle_uncertainty(ds, n)["angle_err"]
    assert np.all(a == 0.3) and src.origin == "COMMON" and src.frame == "CM"
    assert src.labels == ("ANG-ERR-D",)
    # x_err keeps the rule it always had: ANG-ERR-D is not part of it; unknown is NaN
    assert np.all(np.isnan(parse_angle(ds)[1]))


def test_ang_err_d_per_cent_of_the_angle():
    # D0295002: p + 90Zr, ANG-ERR-D in PER-CENT in the 001 COMMON
    ds, n = _ds("D0295002")
    a, src = parse_angle_uncertainty(ds, n)["angle_err"]
    pct = _raw(ds, "ANG-ERR-D")
    assert np.allclose(a, parse_angle(ds)[0] * pct / 100)
    assert src.origin == "COMMON"


def test_ang_err_and_ang_err_d_in_quadrature():
    # F0818002: 20O + p (normal coding, MEV/A); ANG-ERR column and ANG-ERR-D in COMMON
    ds, n = _ds("F0818002")
    a, src = parse_angle_uncertainty(ds, n)["angle_err"]
    err, dig = _raw(ds, "ANG-ERR"), _raw(ds, "ANG-ERR-D")
    assert np.allclose(a, np.sqrt(err**2 + dig**2))
    assert src.origin == "column+COMMON" and set(src.labels) == {"ANG-ERR", "ANG-ERR-D"}
    assert np.array_equal(parse_angle(ds)[1], err)  # x_err: ANG-ERR only


def test_ang_rsl_unspecified_common001():
    # 10633002: n + natMg, ANG-RSL = 5 deg in the 001 COMMON: width not defined
    (m,) = _angular("10633002")
    assert np.all(m.angle_resolution == 5.0)
    assert m.uncertainty_sources["angle_resolution"].convention == "unspecified"
    assert (
        m.uncertainty_sources["angle_resolution"].origin == "COMMON"
        and m.uncertainty_sources["angle_resolution"].frame == "CM"
    )
    assert np.all(m.x_err == 2.5)  # as before: half of it
    assert np.all(np.isnan(m.angle_err))


def test_ang_rsl_column_in_arc_minutes_with_blanks():
    # 21858002: n + 27Al, ANG-RSL in AMIN as a DATA column, blank for most rows
    ds, n = _ds("21858002")
    r, src = parse_angle_uncertainty(ds, n)["angle_resolution"]
    raw = _raw(ds, "ANG-RSL")
    assert np.isnan(raw).any() and np.isfinite(raw).any()
    assert np.array_equal(np.isnan(r), np.isnan(raw))  # missing: NaN, not 0
    assert np.allclose(r[np.isfinite(r)], raw[np.isfinite(raw)] / 60)
    assert src.origin == "column" and src.units == "degrees"


def test_ang_rsl_per_cent_common():
    # 11503002: n + 27Al at 300 MeV, ANG-RSL in PER-CENT (of the angle) in COMMON
    ds, n = _ds("11503002")
    r, src = parse_angle_uncertainty(ds, n)["angle_resolution"]
    assert np.allclose(r, parse_angle(ds)[0] * _raw(ds, "ANG-RSL") / 100)
    assert src.origin == "COMMON" and src.convention == "unspecified"


def test_ang_rsl_fw_column():
    # 21800002: n + 1H near 100 MeV, ANG-RSL-FW column, several energies
    ms = _angular("21800002")
    assert len(ms) > 1
    for m in ms:
        assert m.uncertainty_sources["angle_resolution"].convention == "FW"
        assert m.uncertainty_sources["angle_resolution"].origin == "column"
        assert np.all(m.angle_resolution > 0)
        assert np.allclose(m.x_err, m.angle_resolution / 2)


def test_ang_rsl_hw_and_cosine_digitizing_error_lab():
    # 40042014: n + natTi, COS (lab) with COS-ERR-D, ANG-RSL-HW and EN-RSL-HW in COMMON
    ds, n = _ds("40042014")
    u = parse_angle_uncertainty(ds, n)
    r, rsrc = u["angle_resolution"]
    assert np.all(r == 4.0) and rsrc.convention == "HW" and rsrc.frame == "LAB"
    assert np.all(parse_angle(ds)[1] == 4.0)
    a, asrc = u["angle_err"]
    mu = _raw(ds, "COS")
    dmu = _raw(ds, "COS-ERR-D")
    assert np.allclose(a, np.degrees(dmu / np.sqrt(1 - mu**2)))
    assert asrc.labels == ("COS-ERR-D",) and asrc.origin == "COMMON"


def test_cosine_error_x_err_is_an_angle():
    # 40519003: n + 113In, COS-CM with a COS-ERR column. x4i3 took the arccosine of the
    # cosine error (x_err ~ 89 deg); it is now the error propagated to the angle.
    ds, n = _ds("40519003")
    mu, dmu = _raw(ds, "COS-CM"), _raw(ds, "COS-ERR")
    expected = np.degrees(dmu / np.sqrt(1 - mu**2))
    assert np.allclose(parse_angle(ds)[1], expected)
    a, src = parse_angle_uncertainty(ds, n)["angle_err"]
    assert np.allclose(a, expected) and src.frame == "CM" and src.origin == "column"
    assert np.all(parse_angle(ds)[1] < 5)


def test_ang_rsl_hw_per_cent_common001():
    # 20341003: n + 27Al, ANG-RSL-HW in PER-CENT in the 001 COMMON, COS-CM angles
    ds, n = _ds("20341003")
    r, src = parse_angle_uncertainty(ds, n)["angle_resolution"]
    assert np.allclose(r, parse_angle(ds)[0] * _raw(ds, "ANG-RSL-HW") / 100)
    assert (src.origin, src.convention, src.frame) == ("COMMON", "HW", "CM")


def test_no_angle_heading_is_nan_with_origin_none():
    # 10190006: n + 4He, no angle error or resolution
    (m,) = _angular("10190006")
    for f in ("angle_err", "angle_resolution"):
        assert np.all(np.isnan(getattr(m, f)))
        assert m.uncertainty_sources[f].origin == "none"
    assert np.all(np.isnan(m.x_err))  # was 0 in v1.4


def test_unknown_angle_units_raise():
    ds, n = _ds("14742002")
    ds.units[ds.labels.index("ANG-ERR")] = "FURLONG"
    with pytest.raises(ValueError, match="ANG-ERR in units of FURLONG"):
        parse_angle_uncertainty(ds, n)


# ---- incident energy -----------------------------------------------------------------


def test_en_err_and_en_rsl_common_on_an_angular_distribution():
    # 10306006: EN-ERR = 0.06 MeV and EN-RSL = 0.6 MeV in the 001 COMMON
    (m,) = _angular("10306006")
    assert (
        np.all(m.energy_err == 0.06)
        and m.uncertainty_sources["energy_err"].origin == "COMMON"
    )
    assert np.all(m.energy_resolution == 0.6)
    assert m.uncertainty_sources["energy_resolution"].convention == "unspecified"
    assert m.uncertainty_sources["energy_err"].frame == "LAB"
    assert m.Einc_err == 0.06


def test_en_err_and_en_rsl_fw_columns_on_total_cross_section():
    # 10037003: 54Fe(n,tot), EN-ERR and EN-RSL-FW per point
    ds, n = _ds("10037003")
    (m,) = EnergyDistribution.parse_subentry("10037003", ds, "XS", n_common_columns=n)
    order = np.argsort(parse_inc_energy(ds)[0], kind="stable")
    assert np.allclose(m.energy_err, _raw(ds, "EN-ERR")[order])
    assert np.allclose(m.energy_resolution, _raw(ds, "EN-RSL-FW")[order])
    assert m.uncertainty_sources["energy_resolution"].convention == "FW"
    assert (
        m.uncertainty_sources["energy_err"].origin == "column"
        and m.uncertainty_sources["energy_resolution"].origin == "column"
    )
    assert np.allclose(m.x_err, m.energy_err)


def test_en_rsl_hw_column():
    # 10104002: n + 23Na, EN-RSL-HW column
    ds, n = _ds("10104002")
    r, src = parse_energy_uncertainty(ds, n)["energy_resolution"]
    assert np.allclose(r, _raw(ds, "EN-RSL-HW"))
    assert (src.origin, src.convention) == ("column", "HW")


def test_en_rsl_per_cent_of_the_energy():
    # 11106003: natNe(n,tot), EN-RSL in PER-CENT
    ds, n = _ds("11106003")
    r, src = parse_energy_uncertainty(ds, n)["energy_resolution"]
    assert np.allclose(r, parse_inc_energy(ds)[0] * _raw(ds, "EN-RSL") / 100)
    assert src.units == "MeV"


def test_en_err_dig_common():
    # A0189005: p + 19F, EN-ERR-DIG (digitizing) = 5 keV in COMMON
    ds, n = _ds("A0189005")
    a, src = parse_energy_uncertainty(ds, n)["energy_err"]
    assert np.allclose(a, 0.005) and src.labels == ("EN-ERR-DIG",)
    assert src.origin == "COMMON"


def test_time_of_flight_resolution_becomes_an_energy_width():
    # 10068002: natN(n,tot), EN-RSL in NSEC/M (time per metre of flight path)
    ds, n = _ds("10068002")
    r, src = parse_energy_uncertainty(ds, n)["energy_resolution"]
    E = parse_inc_energy(ds)[0]
    dtau = _raw(ds, "EN-RSL") * 1e-9  # s/m
    m = 939.56542
    gamma = 1 + E / m
    beta = np.sqrt(1 - 1 / gamma**2)
    assert np.allclose(r, m * gamma**3 * beta**3 * 299792458.0 * dtau)
    # non-relativistic check below 1 MeV: dE/E = 2 dt/t
    v = np.sqrt(2 * E / m) * 299792458.0
    low = E < 1
    assert low.any() and np.allclose((r / E)[low], (2 * dtau * v)[low], rtol=0.01)
    assert src.origin == "COMMON" and src.units == "MeV"


def test_en_rsl_not_resonance_energy():
    # EN-RES is the resonance energy (Dictionary 24), never read as a resolution
    ds, n = _ds("10037003")
    ds.labels[ds.labels.index("EN-RSL-FW")] = "EN-RES"
    assert parse_energy_uncertainty(ds, n)["energy_resolution"][1].origin == "none"


def test_en_res_not_incident_energy_error():
    # 14160002: n-p elastic, COMMON EN and EN-RES (resonance energy, Dictionary 24) in MEV.
    # x4i3 reads EN-RES as a full-width resolution, which v1.4 halved into Einc_err.
    from x4i3.exfor_column_parsing import condenseColumn, incidentEnergyParserList
    from functools import reduce

    ds, n = _ds("14160002")
    assert "EN-RES" in ds.labels and "EN" in ds.labels
    x4i3_err = reduce(
        condenseColumn, [c.getError(ds) for c in incidentEnergyParserList]
    )[2:]
    assert np.allclose(x4i3_err, 0.5 * _raw(ds, "EN-RES"))  # what v1.4 used
    E, E_err, units = parse_inc_energy(ds)
    assert np.allclose(E, _raw(ds, "EN")) and units == "MeV"
    assert np.all(np.isnan(E_err))
    unc = parse_energy_uncertainty(ds, n)
    assert unc["energy_err"][1].origin == "none"
    assert unc["energy_resolution"][1].origin == "none"
    # per-nucleon path: EN-RES in MEV/A is not an error either
    i = ds.labels.index("EN")
    j = ds.labels.index("EN-RES")
    ds.units[i] = "MEV/A"
    ds.units[j] = "MEV/A"
    assert np.all(np.isnan(parse_inc_energy(ds)[1]))


def test_unknown_energy_units_raise():
    ds, n = _ds("10037003")
    ds.units[ds.labels.index("EN-ERR")] = "FURLONG"
    with pytest.raises(ValueError, match="EN-ERR in units of FURLONG"):
        parse_energy_uncertainty(ds, n)


def test_origin_without_common_count():
    # parsed without the number of COMMON columns, the origin is not claimed
    ds, _ = _ds("10306006")
    assert parse_angle_uncertainty(ds)["angle_err"][1].origin == "data set"


def test_uncertainty_source_dict_round_trip():
    # exact, including the fields that are None
    for s in (
        NO_SOURCE,
        UncertaintySource("COMMON", ("ANG-ERR",), "CM", None, "degrees"),
        UncertaintySource("column", ("EN-RSL-FW",), "LAB", "FW", "MeV"),
    ):
        d = s.to_dict()
        assert set(d) == {"origin", "labels", "frame", "convention", "units"}
        assert isinstance(d["labels"], list)
        assert UncertaintySource.from_dict(d) == s
    assert NO_SOURCE.to_dict() == {
        "origin": "none",
        "labels": [],
        "frame": None,
        "convention": None,
        "units": None,
    }


# ---- through ExforEntry, sorting and the round trip ---------------------------------


def _natti():
    return ExforEntry(
        "40042",
        Reaction(target=(0, 22), projectile=(1, 0), process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs={"filter_lab_angle": False, "allow_cos": True},
    )


def test_exfor_entry_sets_sources():
    e = _natti()
    (m,) = [m for m in e.measurements if m.subentry == "40042014"]
    assert m.uncertainty_sources["angle_resolution"].origin == "COMMON"
    assert m.uncertainty_sources["energy_resolution"].origin == "COMMON"
    assert m.uncertainty_sources["energy_resolution"].convention == "HW"
    assert np.all(np.diff(m.x) >= 0)
    assert len(m.angle_err) == len(m.x)


def test_fields_follow_the_points_through_sort_and_energy_split():
    # 21800002: several energies, ANG-RSL-FW per point; each point keeps its own
    ds, _ = _ds("21800002")
    angle, E = parse_angle(ds)[0], parse_inc_energy(ds)[0]
    ms = _angular("21800002")
    assert sum(m.rows for m in ms) == len(angle)
    for a, e, r in zip(angle, E, _raw(ds, "ANG-RSL-FW")):
        (m,) = [m for m in ms if np.isclose(m.Einc, e)]
        assert r in m.angle_resolution[np.isclose(m.x, a)]


@pytest.mark.parametrize("subentry", ["10306006", "40042014", "21858002", "10190006"])
def test_angular_round_trip(subentry):
    (m,) = _angular(subentry)
    df = m.to_dataframe("c")
    (r,) = AngularDistribution.from_dataframe(df)
    for f in POINT_UNCERTAINTY_FIELDS + ("x_err",):
        assert np.array_equal(getattr(r, f), getattr(m, f), equal_nan=True), f
    assert r.uncertainty_sources == m.uncertainty_sources
    assert np.isnan(r.Einc_err) == np.isnan(m.Einc_err)
    row = df.iloc[0]
    if all(s.origin == "none" for s in m.uncertainty_sources.values()):
        assert "uncertainty_sources" not in df.columns
        assert not set(POINT_UNCERTAINTY_FIELDS) & set(row["data"])


def test_energy_round_trip():
    ds, n = _ds("10037003")
    (m,) = EnergyDistribution.parse_subentry("10037003", ds, "XS", n_common_columns=n)
    df = m.to_dataframe("c")
    assert df.iloc[0]["uncertainty_sources"]["energy_resolution"]["convention"] == "FW"
    (r,) = EnergyDistribution.from_dataframe(df)
    for f in POINT_UNCERTAINTY_FIELDS + ("x_err",):
        assert np.array_equal(getattr(r, f), getattr(m, f), equal_nan=True), f
    assert r.uncertainty_sources == m.uncertainty_sources


def test_unknown_scalar_errors_are_null_in_the_dataframe():
    # 11116002: n + 2H, no incident-energy error: Einc_err NaN (v1.4: 0), written as null
    m = _angular("11116002")[0]
    assert np.isnan(m.Einc_err)
    df = m.to_dataframe()
    assert df.iloc[0]["energy_err"] is None
    (r,) = AngularDistribution.from_dataframe(df)
    assert np.isnan(r.Einc_err)


def test_to_dataframe_checks_lengths():
    (m,) = _angular("10306006")
    m.x, m.y, m.statistical_err = m.x[:-1], m.y[:-1], m.statistical_err[:-1]
    with pytest.raises(ValueError, match="angle_err"):
        m.to_dataframe()


# ---- unknown is NaN, never 0 ----------------------------------------------------------


def test_zero_error_reproduction_named_column_absent():
    # 10306006 (n + natSi, 9.8 MeV) has DATA-ERR1 and DATA-ERR2 but no DATA-ERR. Parsed
    # with statistical_err_labels=["DATA-ERR"] (as the nucleon-nucleus corpus does for
    # this entry), v1.4 returned statistical errors of 0 for every point.
    with pytest.warns(UserWarning, match=r"\['DATA-ERR'\] not among"):
        e = ExforEntry(
            "10306",
            Reaction(target=(0, 14), projectile=(1, 0), process="EL"),
            "dXS/dA",
            elastic_only=True,
            filter_kwargs={"filter_lab_angle": False, "allow_cos": True},
            parsing_kwargs={
                "statistical_err_labels": ["DATA-ERR"],
                "statistical_err_treatment": "independent",
                "systematic_err_labels": [],
            },
        )
    (m,) = [m for m in e.measurements if m.subentry == "10306006"]
    assert set(m.other_fields) == {"DATA-ERR1", "DATA-ERR2"}
    assert np.all(np.isnan(m.statistical_err))


def test_zero_error_reproduction_only_partial_errors():
    # 20286002 (n + natC): ERR-1 (PER-CENT) and ERR-2, no ERR-T; asked for ERR-T: NaN
    # (v1.4: 0 for all 14 points of each energy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        e = ExforEntry(
            "20286",
            Reaction(target=(0, 6), projectile=(1, 0), process="EL"),
            "dXS/dA",
            elastic_only=True,
            filter_kwargs={"filter_lab_angle": False, "allow_cos": True},
            parsing_kwargs={
                "statistical_err_labels": ["ERR-T"],
                "statistical_err_treatment": "independent",
                "systematic_err_labels": [],
            },
        )
    ms = [m for m in e.measurements if m.subentry == "20286002"]
    assert ms and all(np.all(np.isnan(m.statistical_err)) for m in ms)
    assert all(np.all(m.other_fields["ERR-2"] > 0) for m in ms)


def test_blank_error_cell_is_nan_and_given_cells_unchanged():
    # O0393008 pointer 2: 120Sn(p,p) analyzing power with blank DATA and ERR-T rows
    ds, n = _ds("O0393008", pointer="2")
    raw = _raw(ds, "ERR-T")
    assert np.isnan(raw).any()
    (m,) = _ds_angular(ds, n, "O0393008", "Ay")
    assert m.other_fields["ERR-T"].shape == raw.shape
    order = np.argsort(parse_angle(ds)[0], kind="stable")
    assert np.array_equal(m.statistical_err, raw[order], equal_nan=True)


def _ds_angular(ds, n, subentry, quantity):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return AngularDistribution.parse_subentry(
            subentry, ds, quantity, elastic_only=True, n_common_columns=n
        )


def test_complementary_error_columns_still_combine():
    # O1103005 has ERR-DIG and DATA-ERR; asked for DATA-ERR (independent): points with
    # a blank DATA-ERR are NaN, points with a value keep it (v1.4: blank -> 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds, n = _ds("O1103005")
        (m,) = AngularDistribution.parse_subentry(
            "O1103005",
            ds,
            "dXS/dA",
            parsing_kwargs={
                "statistical_err_labels": ["DATA-ERR"],
                "systematic_err_labels": [],
            },
            elastic_only=True,
            n_common_columns=n,
        )
    de = m.other_fields["DATA-ERR"]
    assert np.isnan(de).any()
    assert np.array_equal(m.statistical_err, np.abs(de), equal_nan=True)
