"""Proton scattering on rare isotopes, measured in inverse kinematics.

EXFOR codes these either in inverse kinematics, the beam nucleus as projectile on a
hydrogen target (1-H-1(16-S-30,EL)1-H-1), or in normal kinematics with the energy per
nucleon of the beam (8-O-20(P,EL)8-O-20 at 43 MEV/A). ``inverse_kinematics=True``
takes both codings of a reaction; each measurement's ``beam`` names the nucleus whose
energy per nucleon ``Einc`` is. The cases are the per-entry frame notes of the ELM
reader elm_predict/expdata.py:

- D0540 (30S, 32S, 34Ar at ~50 MEV/A) and D0542 (38S, 40Ar): inverse-coded, ANG-CM and
  DATA-CM in MB/SR; D0540 carries ERR-SYS 10 % (a normalisation).
- F0818 (18O, 20O at 43 MEV/A): normal-coded with MEV/A.
- F0738 (22O at 46.6 MEV/A): normal-coded, ANG and DATA without -CM. exfor_tools reports
  the coding (lab); expdata.py takes them as CM from the paper, the consumer's call.
- O1011 (sigma_R, 1H(24Ne,NON) and others): EN is the total beam energy in MEV, divided
  by the beam's A.
- C1149 (38S) is not used by expdata.py: its EL and INL subentries hold each other's
  data. Nothing in the coding shows it; it is not tested here.
"""

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.db import __EXFOR_DB__
from exfor_tools.reaction import Reaction, query_for_reaction

P = (1, 1)
FILTER = {"filter_lab_angle": False, "min_num_pts": 4}


def _elastic(entry, nucleus, **kwargs):
    return ExforEntry(
        entry,
        Reaction(target=nucleus, projectile=P, process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs=FILTER,
        **kwargs,
    )


def test_inverse_coding():
    r = Reaction(target=(20, 8), projectile=P, process="EL")
    assert r.inverse() == Reaction(target=P, projectile=(20, 8), process="EL")
    assert r.inverse().inverse() == r
    with pytest.raises(ValueError):
        Reaction(target=(20, 8), projectile=P, product=(1, 0)).inverse()


def test_query_takes_both_codings():
    p30S = Reaction(target=(30, 16), projectile=P, process="EL")
    assert "D0540" not in query_for_reaction(p30S, "dXS/dA")
    assert "D0540" in query_for_reaction(p30S, "dXS/dA", inverse_kinematics=True)
    p20O = Reaction(target=(20, 8), projectile=P, process="EL")
    assert "F0818" in query_for_reaction(p20O, "dXS/dA", inverse_kinematics=True)


@pytest.mark.parametrize(
    "entry,subentry,nucleus,E_per_u,norm",
    [
        ("D0540", "D0540002", (30, 16), 53.0, 0.10),
        ("D0542", "D0542003", (38, 16), 39.0, 0.0),
    ],
)
def test_inverse_coded_elastic(entry, subentry, nucleus, E_per_u, norm):
    assert _elastic(entry, nucleus).measurements == []
    e = _elastic(entry, nucleus, inverse_kinematics=True)
    (m,) = [m for m in e.measurements if m.subentry == subentry]
    assert m.beam == nucleus
    assert (m.Einc, m.Einc_units) == (pytest.approx(E_per_u), "MEV/A")
    assert (m.x_units, m.y_frame) == ("CM-degrees", "CM")
    assert m.systematic_norm_err == pytest.approx(norm)
    assert np.all(m.statistical_err > 0)


@pytest.mark.parametrize(
    "entry,subentry,nucleus,E_per_u,x_units,frame",
    [
        ("F0818", "F0818004", (20, 8), 43.0, "CM-degrees", "CM"),
        ("F0738", "F0738002", (22, 8), 46.6, "LAB-degrees", "LAB"),
    ],
)
def test_normal_coded_per_nucleon(entry, subentry, nucleus, E_per_u, x_units, frame):
    e = _elastic(entry, nucleus, inverse_kinematics=True)
    (m,) = [m for m in e.measurements if m.subentry == subentry]
    assert m.beam == nucleus  # a proton "at 43 MEV/A" was the 20O beam
    assert (m.Einc, m.Einc_units) == (pytest.approx(E_per_u), "MEV/A")
    assert (m.x_units, m.y_frame) == (x_units, frame)


def test_reaction_cross_section_total_beam_energy():
    e = ExforEntry(
        "O1011",
        Reaction(target=(24, 10), projectile=P, process="NON"),
        "XS",
        inverse_kinematics=True,
    )
    (m,) = e.measurements
    ds = next(
        d
        for k, d in __EXFOR_DB__.retrieve(ENTRY="O1011")["O1011"].getDataSets().items()
        if k[1] == m.subentry
    )
    EN = ds.data[0][ds.labels.index("EN")]  # total beam energy, MEV
    assert m.beam == (24, 10)
    assert m.x_units == "MEV/A" and m.x[0] == pytest.approx(EN / 24)


def test_forward_beam_is_the_projectile():
    e = ExforEntry(
        "10391",
        Reaction(target=(90, 40), projectile=(1, 0), process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs=FILTER,
    )
    assert e.measurements and all(m.beam == (1, 0) for m in e.measurements)


def test_curate_query_takes_both_codings():
    from exfor_tools.curate import ReactionEntries, query_for_entries

    p30S = Reaction(target=(30, 16), projectile=P, process="EL")
    kwargs = {"elastic_only": True, "filter_kwargs": FILTER}
    found, _ = query_for_entries(p30S, "dXS/dA", **kwargs)
    assert "D0540" not in found
    found, _ = query_for_entries(p30S, "dXS/dA", inverse_kinematics=True, **kwargs)
    assert "D0540" in found
    assert (
        "D0540"
        in ReactionEntries(p30S, "dXS/dA", inverse_kinematics=True, **kwargs).entries
    )
