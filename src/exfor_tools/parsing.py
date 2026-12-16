import warnings
from collections import defaultdict
from dataclasses import dataclass
from functools import reduce

import numpy as np
from x4i3.exfor_column_parsing import (
    X4ColumnParser,
    X4IndependentColumnPair,
    X4MissingErrorColumnPair,
    angDistUnits,
    angleParserList,
    baseDataKeys,
    condenseColumn,
    crossSectionUnits,
    csDataParserList,
    dataTotalErrorKeys,
    energyUnitConversionFactors,
    energyUnits,
    errorSuffix,
    frameSuffix,
    incidentEnergyParserList,
    noUnits,
    percentUnits,
    resolutionFWSuffix,
    resolutionHWSuffix,
    variableSuffix,
)

# these are the supported quantities at the moment
quantity_matches = {
    # EXFOR qualifies the differential cross section in several ways that leave it a
    # differential cross section. Per the EXFOR dictionary: "AV" is an average (the
    # subentry carries EN-MEAN), "DERIV" is derived data, "DI" is the direct-interaction
    # part, and "MSC" flags an approximate reaction code whose meaning is given in the
    # entry text. "EXL" appears on data whose reaction string is plain elastic
    # scattering. All are matched; the reaction match still requires the right target,
    # projectile and process, and for level-resolved data the excitation-energy filter
    # still selects the channel.
    "dXS/dA": [
        ["DA"],
        ["PAR", "DA"],
        ["DA", "AV"],
        ["PAR", "DA", "AV"],
        ["DA", "DERIV"],
        ["EXL", "DA"],
        ["DI", "DA"],
        ["DI", "DA", "MSC"],
    ],
    "dXS/dRuth": [["DA", "RTH"], ["DA", "RTH/REL"]],
    # EXFOR tabulates the analyzing power under several codes. "POL/DA,ANA" is the
    # modern one; a bare "POL/DA" is the outgoing-particle polarization, which equals
    # the analyzing power for elastic scattering by time-reversal invariance; and
    # "POL/DA,ASY" is the measured asymmetry, which is the analyzing power once the
    # beam polarization is divided out. Older entries use the latter two.
    # "PAR" marks data resolved to a particular level of the residual, which is how
    # EXFOR writes a charge-exchange measurement to the isobaric analog state, e.g.
    # 49-TI-49(P,N)23-V-49,PAR,POL/DA,,ANA. It qualifies the quantity the same way it
    # does for dXS/dA above, and the excitation-energy filter still selects the level.
    "Ay": [
        ["POL/DA", "ANA"],
        ["PAR", "POL/DA", "ANA"],
        ["POL/DA"],
        ["PAR", "POL/DA"],
        ["POL/DA", "ASY"],
        ["PAR", "POL/DA", "ASY"],
    ],
    "Q": [["POL/DA", "SRF"], ["PAR", "POL/DA", "SRF"]],
    "XS": [
        ["SIG"],
        ["PAR", "SIG"],
        ["SIG", "AV"],
        ["PAR", "SIG", "AV"],
    ],
}
quantities = list(quantity_matches.keys())

quantity_symbols = {
    ("DA",): r"$\frac{d\sigma}{d\Omega}$",
    ("DA", "RTH"): r"$\sigma / \sigma_{Rutherford}$",
    ("DA", "RTH/REL"): r"$\sigma / \sigma_{Rutherford}$",
    ("POL/DA", "ANA"): r"$A_y$",
    ("POL/DA", "SRF"): r"$Q$",
    ("SIG",): r"$\sigma$",
}

unit_symbols = {"no-dim": "unitless", "barns/ster": "b/Sr", "barns": "b"}
energyExParserList = [
    X4MissingErrorColumnPair(
        X4ColumnParser(
            match_labels=["E-LVL" + s for s in variableSuffix]
            + ["E-EXC" + s for s in variableSuffix],
            match_units=energyUnits,
        ),
        None,
    ),
    X4IndependentColumnPair(
        X4ColumnParser(
            match_labels=["E-LVL" + s for s in variableSuffix]
            + ["E-EXC" + s for s in variableSuffix],
            match_units=energyUnits,
        ),
        X4ColumnParser(
            match_labels=["E-LVL" + s for s in errorSuffix]
            + ["E-EXC" + s for s in errorSuffix],
            match_units=energyUnits + percentUnits,
        ),
    ),
    X4IndependentColumnPair(
        X4ColumnParser(
            match_labels=["E-LVL" + s for s in variableSuffix]
            + ["E-EXC" + s for s in variableSuffix],
            match_units=energyUnits,
        ),
        X4ColumnParser(
            match_labels=["E-LVL" + s for s in resolutionFWSuffix]
            + ["E-EXC" + s for s in resolutionFWSuffix],
            match_units=energyUnits + percentUnits,
            scale_factor=0.5,
        ),
    ),
    X4IndependentColumnPair(
        X4ColumnParser(
            match_labels=["E-LVL" + s for s in variableSuffix]
            + ["E-EXC" + s for s in variableSuffix],
            match_units=energyUnits,
        ),
        X4ColumnParser(
            match_labels=["E-LVL" + s for s in resolutionHWSuffix]
            + ["E-EXC" + s for s in resolutionHWSuffix],
            match_units=energyUnits + percentUnits,
        ),
    ),
]


def parse_data_errors(data_set, labels, xs, xs_units, match_units):
    r"""
    The error columns ``labels`` of a data set, converted to the units ``xs_units`` of
    its values ``xs``: a list with one entry per label, in order. An entry is None if
    the column's units are not among ``match_units`` (x4i3 then reads nothing), e.g. an
    ``ASSUM1-ERR`` in MB beside angular data in MB/SR: it is not an error of the values.
    The caller decides what a None means; the list stays aligned with ``labels``.
    A blank cell of an error column is NaN (unknown); a stated 0 stays 0.

    A label may legitimately repeat: some subentries carry two DATA-ERR columns, one in
    per-cent and one in absolute units, each mostly null, which together make up the
    uncertainty. They are taken in order, one per occurrence of the label in ``labels``.
    """
    errs = []
    seen_labels = defaultdict(int)
    for label in labels:
        idx = [i for i, value in enumerate(data_set.labels) if value == label]
        if not idx:
            raise ValueError(f"Subentry does not have a column called {label}")
        occurrence = seen_labels[label]
        seen_labels[label] += 1
        if occurrence >= len(idx):
            raise ValueError(
                f"Requested {occurrence + 1} {label} columns, found {len(idx)}"
            )

        err_parser = X4ColumnParser(match_labels=[label], match_units=match_units)
        err = err_parser.getColumn(idx[occurrence], data_set)
        err_units = err[1]
        if err_units is None:
            errs.append(None)
            continue

        # a blank cell is an unknown error: NaN, not zero
        err_data = np.array(err[2:], dtype=np.float64)
        if "PER-CENT" in err_units:
            err_data *= xs / 100
        elif err_units != xs_units:
            raise ValueError(
                f"Attempted to extract error column {err[0]} with incompatible units "
                f"{err_units} for data column with units {xs_units}"
            )
        errs.append(err_data)
    return errs


def parse_energy_dependent_xs(data_set, data_error_columns=["DATA-ERR"]):
    r"""
    Extract energy dependent quantities (e.g. total cross section, polarization).
    Returns the values, one error array per label in ``data_error_columns`` (in order),
    and the units. An error column whose units cannot be converted is an error.
    """
    xs = reduce(condenseColumn, [c.getValue(data_set) for c in csDataParserList])
    if xs[1] not in crossSectionUnits + noUnits:
        raise ValueError(
            f"Cannot parse data column with units {xs[1]}, expected one of {crossSectionUnits + noUnits}"
        )
    units = xs[1]
    xs = np.array(xs[2:], dtype=np.float64)

    xs_err = parse_data_errors(
        data_set,
        data_error_columns,
        xs,
        units,
        crossSectionUnits + percentUnits + noUnits,
    )
    for label, err in zip(data_error_columns, xs_err):
        if err is None:
            raise ValueError(
                f"Cannot convert error column {label} to the units of the data ({units})"
            )
    return xs, xs_err, units


def _differential_data_parser():
    return X4ColumnParser(
        match_labels=reduce(
            lambda x, y: x + y,
            [[b + s for s in variableSuffix + frameSuffix] for b in baseDataKeys],
        ),
        match_units=angDistUnits + noUnits,
    )


def parse_value_frame(data_set):
    r"""
    Frame of the value column of a differential data set, from its EXFOR label:
    ``("CM", label)`` for a label with the ``-CM`` suffix (``DATA-CM``,
    ``RATIO-CM``), otherwise ``("LAB", label)`` (plain ``DATA``, ``DATA-MEAN``, ...).

    EXFOR codes the frame of the values and of the angles separately (``DATA``
    vs ``DATA-CM``; ``ANG`` vs ``ANG-CM``). An absolute cross section in the
    laboratory frame needs the solid-angle Jacobian dOmega_lab/dOmega_cm, not
    only an angle conversion, to become a CM cross section; ratios to
    Rutherford and analyzing powers are frame invariant. This only reports the
    coding; the consumer decides what to do with it.
    """
    data_parser = _differential_data_parser()
    match_idxs = data_parser.allMatches(data_set)
    if len(match_idxs) != 1:
        raise ValueError(f"Expected only one DATA column, found {len(match_idxs)}")
    label = data_parser.getColumn(match_idxs[0], data_set)[0]
    return ("CM" if label.endswith("-CM") else "LAB"), label


def parse_differential_data(
    data_set,
    data_error_columns=["DATA-ERR"],
):
    r"""
    Extract differential cross section (potentially as ratio to Rutherford).
    Returns the values, one entry per label in ``data_error_columns`` (in order: the
    error array, or None for a column whose units cannot be converted to the data's,
    see :func:`parse_data_errors`), and the units.
    The frame of the values is given by :func:`parse_value_frame`.
    """
    data_parser = _differential_data_parser()
    match_idxs = data_parser.allMatches(data_set)
    if len(match_idxs) != 1:
        raise ValueError(f"Expected only one DATA column, found {len(match_idxs)}")
    data_column = data_parser.getColumn(match_idxs[0], data_set)
    xs_units = data_column[1]
    xs = np.array(data_column[2:], dtype=np.float64)

    xs_err = parse_data_errors(
        data_set,
        data_error_columns,
        xs,
        xs_units,
        angDistUnits + percentUnits + noUnits,
    )
    return xs, xs_err, xs_units


def parse_flag(data_set):
    r"""
    The EXFOR ``FLAG`` column of a data set, one float per row (NaN where the row has
    no flag), or None if the data set has no FLAG column. Flags mark rows that belong
    together, e.g. repeated measurements ("Measurement 1/2/3" in 10277); their meaning
    is the free text of the BIB keyword FLAG (``exfor_entry.extract_flag_notes``).
    """
    idx = [i for i, label in enumerate(data_set.labels) if label == "FLAG"]
    if not idx:
        return None
    if len(idx) > 1:
        raise ValueError(f"Expected at most one FLAG column, found {len(idx)}")
    return np.array(
        [np.nan if row[idx[0]] is None else row[idx[0]] for row in data_set.data],
        dtype=np.float64,
    )


def parse_ex_energy(data_set):
    Ex = reduce(condenseColumn, [c.getValue(data_set) for c in energyExParserList])

    missing_Ex = np.all([a is None for a in Ex[2:]])
    Ex_units = Ex[1]

    Ex = np.array(
        Ex[2:],
        dtype=np.float64,
    )
    if missing_Ex:
        return Ex, Ex, None

    Ex_err = reduce(condenseColumn, [c.getError(data_set) for c in energyExParserList])
    missing_Ex_err = np.all([a is None for a in Ex_err[2:]])
    if missing_Ex_err:
        # an excitation energy without an error column: its error is unknown
        return Ex, np.full_like(Ex, np.nan), Ex_units

    if Ex_err[1] != Ex_units:
        raise ValueError(
            f"Inconsistent units for Ex and Ex error: {Ex_units} and {Ex_err[1]}"
        )
    Ex_err = np.array(
        Ex_err[2:],
        dtype=np.float64,
    )

    return Ex, Ex_err, Ex_units


def parse_angle(data_set):
    angle = reduce(condenseColumn, [c.getValue(data_set) for c in angleParserList])
    if angle[1] != "degrees":
        raise ValueError(f"Cannot parse angle in units of {angle[1]}")
    if angle[0] == "ANG-CM":
        units = "CM-degrees"
    elif angle[0][-3:] == "ANG":
        units = "LAB-degrees"
    elif angle[0] == "COS-CM":
        units = "CM-degrees"
    elif angle[0][-3:] == "COS":
        units = "LAB-degrees"
    else:
        raise ValueError(
            f"Cannot parse angle frame from {angle[0]}, expected -CM or -LAB suffix"
        )
    angle = np.array(
        angle[2:],
        dtype=np.float64,
    )
    return angle, angle_x_err(data_set), units


#: incident energies per nucleon (inverse kinematics), to MeV per nucleon; x4i3's energy units do not include them
PER_NUCLEON_ENERGY_UNITS = {
    "KEV/A": 1e-3,
    "MEV/A": 1.0,
    "GEV/A": 1e3,
    "MEV/U": 1.0,
    "GEV/U": 1e3,
}
_INC_ENERGY_LABELS = ["EN" + s for s in variableSuffix]

#: full-width resolution suffixes of the incident energy. x4i3's resolutionFWSuffix also has
#: -RES, but EN-RES is the resonance energy (EXFOR Dictionary 24), not a resolution: it is
#: never read as an error of the incident energy.
_INC_ENERGY_FW_SUFFIX = [s for s in resolutionFWSuffix if s != "-RES"]
_INC_ENERGY_ERROR_LABELS = (
    [("EN" + s, 1.0) for s in errorSuffix]
    + [("EN" + s, 0.5) for s in _INC_ENERGY_FW_SUFFIX]
    + [("EN" + s, 1.0) for s in resolutionHWSuffix]
)


def _without_en_res(pair):
    """An x4i3 incident-energy column pair whose error parser no longer matches EN-RES."""
    err = getattr(pair, "column2Parser", None)
    if err is None or "EN-RES" not in (err.match_labels or []):
        return pair
    if type(pair) is not X4IndependentColumnPair:
        raise NotImplementedError(f"EN-RES in an x4i3 {type(pair).__name__}")
    return X4IndependentColumnPair(
        pair.column1Parser,
        X4ColumnParser(
            match_labels=[l for l in err.match_labels if l != "EN-RES"],
            match_units=err.match_units,
            scale_factor=err.scale_factor,
            off_set=err.off_set,
        ),
    )


#: x4i3's incidentEnergyParserList without EN-RES as an incident-energy resolution
_incident_energy_parsers = [_without_en_res(p) for p in incidentEnergyParserList]


def _reaction_members(data_set):
    """The single X4Reactions of a data set: itself, or the members of a combination (one level deep)."""
    reactions = getattr(data_set, "reaction", None) or []
    if not reactions:
        return []
    r = reactions[0]
    members = getattr(r, "reaction_list", None)
    return [
        m
        for m in (members if members else [r])
        if hasattr(m, "proj") and hasattr(m, "targ")
    ]


def _mass_number(particle):
    """Mass number of an x4i3 particle/nucleus; a natural target (A = 0 or -3000) gets its element's mean mass."""
    A = particle.getA()
    if A is None:
        return None
    if A <= 0:
        Z = particle.getZ()
        if not Z:
            return None
        import periodictable

        return float(periodictable.elements[Z].mass)
    return float(A)


#: inverse kinematics is recognised only on nucleon-like targets: H and He isotopes (or natural H, He)
INVERSE_KINEMATICS_MAX_TARGET_Z = 2


def inverse_kinematics_projectile_A(data_set):
    """The projectile's mass number if the data set is in inverse kinematics, else None.

    Inverse kinematics here means a projectile heavier than a light, nucleon-like target -- target Z <= 2 (H or He,
    isotopic or natural), e.g. 1-H-1(11-NA-27,NON), or d/alpha on H. Ordinary heavy-ion data on a heavier target
    (e.g. 28Si on 16O) is not inverse kinematics and keeps its energy as given. For a coupled combination
    ((R1)=(R2)) the data set is inverse if any member is coded inverse (the other member is then the forward coding
    of the same measurement).
    """
    for r in _reaction_members(data_set):
        try:
            Zt = r.targ.getZ()
            Ap, At = _mass_number(r.proj), _mass_number(r.targ)
        except Exception:
            continue
        if Zt is None or not (0 < Zt <= INVERSE_KINEMATICS_MAX_TARGET_Z):
            continue
        if Ap is not None and At is not None and Ap > At:
            return int(Ap)
    return None


def _A_Z(particle):
    """(A, Z) of an x4i3 particle or nucleus, a natural target's A (0 or -3000) as 0; None if either is unknown."""
    try:
        A, Z = int(particle.getA()), int(particle.getZ())
    except (AttributeError, TypeError, ValueError):
        return None
    return (0 if A < 0 else A), Z


def parse_beam(data_set):
    """(A, Z) of the beam: the nucleus whose kinetic energy the incident energy (EN) is; None if not known.

    It is the coded projectile, except in an inverse-kinematics experiment coded in normal kinematics: a projectile
    of mass number 1 with the energy given per nucleon (MEV/A, MEV/U, ...), e.g. 8-O-20(P,EL) at 43 MEV/A (F0818),
    where the beam was the 20O; then it is the coded target. In inverse coding (1-H-1(8-O-20,EL), see
    inverse_kinematics_projectile_A) it is the projectile. A per-nucleon energy (units "MEV/A" from
    parse_inc_energy) is per nucleon of this nucleus; converting it (e.g. to an equivalent proton energy) is the
    caller's choice.
    """
    members = _reaction_members(data_set)
    if not members:
        return None
    projectiles = [_A_Z(r.proj) for r in members]
    A_inverse = inverse_kinematics_projectile_A(data_set)
    if A_inverse is not None:
        return next((p for p in projectiles if p and p[0] == A_inverse), None)
    per_nucleon = any(
        str(u).upper() in PER_NUCLEON_ENERGY_UNITS
        for label, u in zip(data_set.labels, data_set.units)
        if label in _INC_ENERGY_LABELS + ["EN-MIN", "EN-MAX"]
    )
    if projectiles[0] and projectiles[0][0] == 1 and per_nucleon:
        return _A_Z(members[0].targ)
    return projectiles[0]


def _projectile_A(data_set):
    """The projectile's mass number (first member with one), for converting a total-energy error column."""
    for r in _reaction_members(data_set):
        try:
            A = r.proj.getA()
        except Exception:
            continue
        if A and A > 0:
            return int(A)
    return None


def _column(data_set, i, scale=1.0):
    return np.array(
        [np.nan if r[i] is None else r[i] * scale for r in data_set.data],
        dtype=np.float64,
    )


def _per_nucleon_error(data_set, labels, units, value, A_proj):
    """The incident-energy error column(s) for a per-nucleon value, converted to MeV per nucleon: per-nucleon units
    scale directly, PER-CENT is relative to the value, and a total-energy unit (MEV, KEV, ...) is divided by the
    projectile's mass number. -RSL/-RSL-FW (full width) is halved. NaN if no error column.
    """
    for label, width_factor in _INC_ENERGY_ERROR_LABELS:
        if label not in labels:
            continue
        j = labels.index(label)
        u = units[j]
        if u in PER_NUCLEON_ENERGY_UNITS:
            return _column(data_set, j, PER_NUCLEON_ENERGY_UNITS[u] * width_factor)
        if u == "PER-CENT":
            return np.abs(value) * _column(data_set, j, width_factor / 100.0)
        if u in energyUnitConversionFactors:
            if A_proj is None:
                raise ValueError(
                    f"Incident energy per nucleon with error {label} in {u}, but the projectile's mass number is unknown"
                )
            return _column(
                data_set, j, energyUnitConversionFactors[u] * width_factor / A_proj
            )
        raise ValueError(f"Cannot parse incident energy error {label} in units of {u}")
    return np.full_like(value, np.nan)


def _parse_inc_energy_per_nucleon(data_set):
    """(Einc, Einc_err, "MEV/A") for a data set whose incident energy columns are per nucleon (MEV/A, MEV/U, ...),
    in MeV per nucleon, else None.

    The value is EN (or EN-MEAN, EN-APRX, ...); if several such columns are per nucleon, EN is used and any other
    ambiguity is an error. With only EN-MIN and EN-MAX, the value is their midpoint and the error their half-width.
    Errors come from EN-ERR, EN-RSL/EN-RSL-FW (halved) or EN-RSL-HW (never EN-RES, the resonance energy) in per-nucleon units, PER-CENT or a total-energy unit
    (divided by the projectile's mass number)."""
    labels = list(data_set.labels)
    units = [str(u).upper() for u in data_set.units]
    idx = [
        i
        for i, (lab, u) in enumerate(zip(labels, units))
        if lab in _INC_ENERGY_LABELS and u in PER_NUCLEON_ENERGY_UNITS
    ]
    bounds = {
        lab: i
        for i, (lab, u) in enumerate(zip(labels, units))
        if lab in ("EN-MIN", "EN-MAX") and u in PER_NUCLEON_ENERGY_UNITS
    }
    if not idx and not bounds:
        return None
    if idx:
        if len(idx) > 1:
            exact = [i for i in idx if labels[i] == "EN"]
            if len(exact) != 1:
                raise ValueError(
                    "Ambiguous per-nucleon incident energy: columns "
                    + ", ".join(labels[i] for i in idx)
                )
            idx = exact
        i = idx[0]
        e = _column(data_set, i, PER_NUCLEON_ENERGY_UNITS[units[i]])
        err = _per_nucleon_error(data_set, labels, units, e, _projectile_A(data_set))
        return e, err, "MEV/A"
    if set(bounds) != {"EN-MIN", "EN-MAX"}:
        raise ValueError(
            f"Per-nucleon incident energy given only as {', '.join(bounds)}"
        )
    lo = _column(
        data_set, bounds["EN-MIN"], PER_NUCLEON_ENERGY_UNITS[units[bounds["EN-MIN"]]]
    )
    hi = _column(
        data_set, bounds["EN-MAX"], PER_NUCLEON_ENERGY_UNITS[units[bounds["EN-MAX"]]]
    )
    return 0.5 * (lo + hi), 0.5 * np.abs(hi - lo), "MEV/A"


def parse_inc_energy(data_set):
    """(Einc, Einc_err, units) of a data set, in the laboratory frame.

    Ordinary kinematics, including heavy ions on heavier-than-He targets given in MEV: the beam energy in MeV, units
    "MeV".

    Inverse kinematics (a projectile heavier than an H or He target, see inverse_kinematics_projectile_A, e.g.
    1-H-1(11-NA-27,NON)), or any data set whose energy is given per nucleon: the beam energy *per nucleon*, in MeV
    per nucleon, units "MEV/A". A per-nucleon column (MEV/A, MEV/U, ...) is converted to MeV per nucleon; for inverse
    kinematics a total beam energy (MEV, ...) is divided by the projectile's mass number. Any further conversion
    (e.g. to an equivalent proton energy on the heavy nucleus) is the caller's choice. Energy windows (Einc_range)
    are applied to this returned value, so for inverse kinematics they are per-nucleon windows.
    """
    per_nucleon = _parse_inc_energy_per_nucleon(data_set)
    if per_nucleon is not None:
        return per_nucleon
    Einc_lab = reduce(
        condenseColumn, [c.getValue(data_set) for c in _incident_energy_parsers]
    )

    Einc_units = Einc_lab[1]
    if Einc_lab[0][-3:] == "-CM":
        raise NotImplementedError("Incident energy in CM frame!")

    Einc_lab = np.array(
        Einc_lab[2:],
        dtype=np.float64,
    )

    Einc_lab_err = reduce(
        condenseColumn, [c.getError(data_set) for c in _incident_energy_parsers]
    )
    missing_err = np.all([a is None for a in Einc_lab_err[2:]])
    if not missing_err:
        if Einc_lab_err[1] != Einc_units:
            raise ValueError(
                "Inconsistent units for Einc and Einc error: "
                f"{Einc_units} and {Einc_lab_err[1]}"
            )
    Einc_lab_err = np.array(
        Einc_lab_err[2:],
        dtype=np.float64,
    )

    A_proj = inverse_kinematics_projectile_A(data_set)
    if A_proj is not None and Einc_units == "MeV":
        # total heavy-ion beam energy -> MeV per nucleon, the same convention as data quoted in MEV/A
        return Einc_lab / A_proj, Einc_lab_err / A_proj, "MEV/A"

    return Einc_lab, Einc_lab_err, Einc_units


def parse_energy_distribution(
    subentry,
    data_set,
    data_error_columns=None,
    vocal=False,
):
    r"""
    Extracts energy differential cross sections, returning incident and
    product excitation energy in MeV, energies and error in energy in MeV,
    and differential cross section and its error in mb/MeV all in a numpy array.
    """
    if vocal:
        print(
            f"Found subentry {subentry} with the following columns:\n{data_set.labels}"
        )

    if data_error_columns is None:
        data_error_columns = [b + "-ERR" for b in baseDataKeys] + dataTotalErrorKeys

    try:
        # parse incident energy if it's present
        Einc_lab, Einc_lab_err, Einc_units = parse_inc_energy(data_set)

        # parse excitation energy if it's present
        Ex, Ex_err, Ex_units = parse_ex_energy(data_set)

        # parse diff xs
        xs, xs_err, xs_units = parse_energy_dependent_xs(
            data_set, data_error_columns=data_error_columns
        )
    except Exception as e:
        new_exception = type(e)(f"Error while parsing {subentry}: {e}")
        raise new_exception from e

    if vocal:
        if len(xs_err) == 0 or np.all([np.all(~(np.asarray(d) > 0)) for d in xs_err]):
            print(f"Warning: subentry {subentry} has no reported data errors")

    return (
        Einc_lab,
        Einc_lab_err,
        Ex,
        Ex_err,
        xs,
        np.array(xs_err, dtype=np.float64).reshape(len(xs_err), len(xs)),
        data_error_columns,
        (Einc_units, Ex_units, xs_units),
    )


def parse_angular_distribution(
    subentry,
    data_set,
    data_error_columns=None,
    vocal=False,
):
    r"""
    Extracts angular differential cross sections, returning incident and
    product excitation energy in MeV, angles and error in angle in degrees,
    and differential cross section and its error in mb/Sr all in a numpy array.
    """
    if vocal:
        print(
            f"Found subentry {subentry} with the following columns:\n{data_set.labels}"
        )

    if data_error_columns is None:
        data_error_columns = [b + "-ERR" for b in baseDataKeys] + dataTotalErrorKeys

    try:
        # parse angle
        angle, angle_err, angle_units = parse_angle(data_set)

        # parse energy if it's present
        Einc_lab, Einc_lab_err, Einc_units = parse_inc_energy(data_set)

        # parse excitation energy if it's present
        Ex, Ex_err, Ex_units = parse_ex_energy(data_set)

        # parse diff xs
        xs, xs_err, xs_units = parse_differential_data(
            data_set, data_error_columns=data_error_columns
        )
    except Exception as e:
        new_exception = type(e)(f"Error while parsing {subentry}: {e}")
        raise new_exception from e

    # an error column in units that cannot be converted to the data's is not an error of
    # the data (e.g. ASSUM1-ERR in MB): drop it together with its label
    dropped = [l for l, e in zip(data_error_columns, xs_err) if e is None]
    error_columns = [l for l, e in zip(data_error_columns, xs_err) if e is not None]
    xs_err = [e for e in xs_err if e is not None]
    if dropped:
        warnings.warn(
            f"Subentry {subentry}: error columns {dropped} cannot be converted to the"
            " units of the data and are not used"
        )

    N = data_set.numrows()
    data_err = np.zeros((len(xs_err), N))
    data = np.zeros((7, N))

    # Unknown errors stay NaN. Without an excitation energy (e.g. elastic data) the level
    # is taken as Ex = 0 exactly, so its error is 0 by convention, not an unknown.
    no_Ex = np.isnan(Ex)
    data[:, :] = [
        Einc_lab,
        Einc_lab_err,
        np.where(no_Ex, 0.0, Ex),
        np.where(no_Ex, 0.0, Ex_err),
        angle,
        angle_err,
        xs,
    ]

    if vocal:
        if len(xs_err) == 0 or np.all([np.all(~(np.asarray(d) > 0)) for d in xs_err]):
            print(f"Warning: subentry {subentry} has no reported data errors")

    if xs_err:
        data_err[:, :] = xs_err

    return (
        data,
        data_err,
        error_columns,
        (angle_units, Einc_units, Ex_units, xs_units),
    )


# ----------------------------------------------------------------------------------------
# Per-point uncertainty and resolution of the angle and of the incident energy
# ----------------------------------------------------------------------------------------
#
# Headings and their meaning, from EXFOR Dictionary 24 (data headings; the IAEA-NDS
# exfor_dictionary conversion, latest.json; x4i3's dict24.txt is an abbreviated copy):
#
#   ANG-ERR     Angle error                        -> uncertainty
#   ANG-ERR-D   Digitizing error of angle          -> uncertainty
#   ANG-RSL     Angular resolution                 -> resolution, width not defined
#   ANG-RSL-FW  Angular resolution (full width)    -> resolution, FW
#   ANG-RSL-HW  Angular resolution (half width)    -> resolution, HW
#   COS-ERR     Cosine error                       -> uncertainty (of the cosine)
#   COS-ERR-D   Digitizing error of cosine         -> uncertainty (of the cosine)
#   COS-RSL     Cosine angular resolution          -> resolution, width not defined
#   EN-ERR      Uncertainty in incident projectile energy           -> uncertainty
#   EN-ERR-DIG  Digitizing error of incident particle energy        -> uncertainty
#   EN-RSL      Incident projectile energy resolution (Unspecified) -> resolution
#   EN-RSL-FW   Incident projectile energy resolution (Full width)  -> resolution, FW
#   EN-RSL-HW   Incident projectile energy resolution (Half width)  -> resolution, HW
#
# Dictionary 24 has no -CM form of these headings: they belong to the frame of the angle
# column they qualify (ANG / COS: laboratory, ANG-CM / COS-CM: centre of mass). A -CM
# form, if met, is read in the CM frame. EN-RES is the *resonance energy*, not a
# resolution (x4i3 reads it as one; it is not read here, nor in Einc_err / x_err). E-ERR, E-RSL, ... qualify the
# energy E of the outgoing particle, not the incident energy, and are not read here.
# Numbered headings (ANG1-ERR, EN-ERR1, EN-RSL-HW1, ...) are defined in the BIB of their
# entry and are not read either.

#: angle units (EXFOR Dictionary 25: ADEG degrees, AMIN minutes of arc, ARAD radians;
#: RAD as x4i3 reads it), to degrees
ANGLE_UNITS_DEG = {
    "ADEG": 1.0,
    "AMIN": 1.0 / 60.0,
    "ARAD": 180.0 / np.pi,
    "RAD": 180.0 / np.pi,
}
#: energy units to MeV (x4i3's, plus MICRO-EV; not "K", a temperature)
ENERGY_UNITS_MEV = {
    "GEV": 1e3,
    "MEV": 1.0,
    "KEV": 1e-3,
    "EV": 1e-6,
    "MILLI-EV": 1e-9,
    "MICRO-EV": 1e-12,
}
#: time-of-flight resolution units (time per flight-path length), to s/m
TIME_PER_LENGTH_UNITS = {"NSEC/M": 1e-9, "MICROSEC/M": 1e-6, "MSEC/M": 1e-3}
#: rest energies (MeV) of the nucleons; another beam is taken as A atomic mass units
_NEUTRON_MASS, _PROTON_MASS, _AMU = 939.56542, 938.27209, 931.49410
_C = 299792458.0  # m/s

ANGLE_ERR_HEADINGS = ("ANG-ERR", "ANG-ERR-D", "COS-ERR", "COS-ERR-D")
ANGLE_RESOLUTION_HEADINGS = {
    "ANG-RSL-FW": "FW",
    "ANG-RSL-HW": "HW",
    "ANG-RSL": "unspecified",
    "COS-RSL": "unspecified",
}
ENERGY_ERR_HEADINGS = ("EN-ERR", "EN-ERR-DIG")
ENERGY_RESOLUTION_HEADINGS = {
    "EN-RSL-FW": "FW",
    "EN-RSL-HW": "HW",
    "EN-RSL": "unspecified",
}
#: the per-point uncertainty fields of a Distribution, in this order
POINT_UNCERTAINTY_FIELDS = (
    "angle_err",
    "angle_resolution",
    "energy_err",
    "energy_resolution",
)


@dataclass(frozen=True)
class UncertaintySource:
    r"""Where a per-point uncertainty or resolution came from.

    source: ``"column"`` (a DATA column), ``"COMMON"`` (a COMMON value, the same for
        every point), ``"column+COMMON"`` (both), ``"data set"`` (read from the data
        set, but whether from COMMON or DATA is not known: the parse was not given the
        number of COMMON columns), or ``"none"`` (no such heading: the values are NaN).
    labels: the EXFOR headings read, in column order.
    frame: ``"LAB"`` or ``"CM"`` for an angle (the frame of the ANG or ANG-CM column it
        belongs to); ``"LAB"`` for the incident energy; None when there is no source.
    convention: for a resolution, the width as the heading defines it: ``"FW"`` (full
        width), ``"HW"`` (half width) or ``"unspecified"`` (ANG-RSL, EN-RSL); None for
        an uncertainty.
    units: units of the values (``"degrees"``, ``"MeV"``, ``"MEV/A"``).
    """

    source: str = "none"
    labels: tuple = ()
    frame: str = None
    convention: str = None
    units: str = None

    def to_dict(self):
        return {
            "source": self.source,
            "labels": list(self.labels),
            "frame": self.frame,
            "convention": self.convention,
            "units": self.units,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            source=d.get("source", "none"),
            labels=tuple(d.get("labels") or ()),
            frame=d.get("frame"),
            convention=d.get("convention"),
            units=d.get("units"),
        )


NO_SOURCE = UncertaintySource()


def count_common_columns(entry_data, subentry, pointer=None):
    r"""The number of COMMON columns (entry 001 COMMON, then the subentry's COMMON) at
    the start of the x4i3 data set of ``subentry`` / ``pointer``: x4i3 puts them before
    the DATA columns and drops the columns of other pointers, as done here. None if it
    cannot be told."""
    n = 0
    try:
        for key in (subentry[:-3] + "001", subentry):
            sub = entry_data[key] if key in entry_data.keys() else None
            if sub is None or "COMMON" not in sub.keys():
                continue
            c = sub["COMMON"]
            other = []
            for p in [x for x in c.pointers.keys() if x != pointer]:
                other += c.pointers[p]
            n += sum(1 for i in range(c.numcols) if c.pointers == {} or i not in other)
    except Exception:
        return None
    return n


def _source(columns, n_common_columns):
    """'column' / 'COMMON' / 'column+COMMON' / 'data set' for the column indices used."""
    if not columns:
        return "none"
    if n_common_columns is None:
        return "data set"
    kinds = {"COMMON" if i < n_common_columns else "column" for i in columns}
    return "column+COMMON" if len(kinds) == 2 else kinds.pop()


def _raw_column(data_set, i):
    return np.array(
        [np.nan if r[i] is None else r[i] for r in data_set.data], dtype=np.float64
    )


def _quadrature(arrays):
    """Per point, the quadrature sum of the arrays that are given there (NaN where none is)."""
    a = np.array(arrays, dtype=np.float64)
    given = np.isfinite(a)
    out = np.sqrt(np.sum(np.where(given, a, 0.0) ** 2, axis=0))
    out[~given.any(axis=0)] = np.nan
    return out


def _angle_value_column(data_set):
    """(label, angle in degrees) of the angle column x4i3 reads (parse_angle), or None."""
    angle = reduce(condenseColumn, [c.getValue(data_set) for c in angleParserList])
    if angle[0] is None:
        return None
    return angle[0], np.array(angle[2:], dtype=np.float64)


def _angle_column_in_degrees(data_set, i, label, angle_label, angle_deg):
    """An angle-uncertainty column (ANG-*, COS-*) in degrees; raises on units it cannot convert."""
    u = str(data_set.units[i]).upper()
    v = _raw_column(data_set, i)
    if label.startswith("COS"):
        # an uncertainty of the cosine mu, propagated to the angle: dtheta = dmu / sin(theta)
        if not angle_label.startswith("COS"):
            raise ValueError(f"{label} given with an angle column {angle_label}")
        if u in ("NO-DIM",):
            dmu = v
        elif u == "PER-CENT":
            dmu = np.abs(np.cos(np.radians(angle_deg))) * v / 100.0
        else:
            raise ValueError(f"Cannot parse {label} in units of {u}")
        sin = np.abs(np.sin(np.radians(angle_deg)))
        with np.errstate(divide="ignore", invalid="ignore"):
            # at 0 and 180 degrees, 1 - |cos| = theta^2 / 2 to second order
            return np.degrees(
                np.where(sin > 1e-12, np.abs(dmu) / sin, np.sqrt(2 * np.abs(dmu)))
            )
    if u in ANGLE_UNITS_DEG:
        return np.abs(v) * ANGLE_UNITS_DEG[u]
    if u == "PER-CENT":
        return np.abs(angle_deg) * np.abs(v) / 100.0
    raise ValueError(f"Cannot parse {label} in units of {u}")


def _heading_columns(data_set, headings):
    """[(column index, base heading, frame override)] of the columns whose label is one of
    ``headings`` or its -CM form, in column order."""
    out = []
    for i, label in enumerate(data_set.labels):
        if label in headings:
            out.append((i, label, None))
        elif label.endswith("-CM") and label[:-3] in headings:
            out.append((i, label[:-3], "CM"))
    return out


def _angle_columns(data_set):
    """(angle label, angle in degrees, frame, [(column, base heading, frame, degrees)])
    for the angle-uncertainty and -resolution columns of a data set; None if it has no
    angle column."""
    value = _angle_value_column(data_set)
    if value is None:
        return None
    angle_label, angle_deg = value
    frame = "CM" if angle_label.endswith("-CM") else "LAB"
    columns = [
        (
            i,
            base,
            f or frame,
            _angle_column_in_degrees(data_set, i, base, angle_label, angle_deg),
        )
        for i, base, f in _heading_columns(
            data_set, ANGLE_ERR_HEADINGS + tuple(ANGLE_RESOLUTION_HEADINGS)
        )
    ]
    return angle_label, angle_deg, frame, columns


def angle_x_err(data_set):
    r"""``x_err`` of an angular distribution, in degrees: per point, the stated angle
    error (ANG-ERR, or COS-ERR propagated to the angle), else the half width of the
    angular resolution (ANG-RSL-HW; half of ANG-RSL-FW, ANG-RSL or COS-RSL), else NaN.

    This is the rule exfor_tools has always used through x4i3, now read from the same
    columns as parse_angle_uncertainty. Unlike x4i3 it converts a cosine error to an
    angle (x4i3 took its arccosine) and reads AMIN / ARAD columns (x4i3 ignored them).
    The digitizing error ANG-ERR-D is not part of it, as before; it is in angle_err.
    """
    n = data_set.numrows()
    x_err = np.full(n, np.nan)
    cols = _angle_columns(data_set)
    if cols is None:
        return x_err
    order = [(("ANG-ERR", "COS-ERR"), 1.0), (("ANG-RSL-HW",), 1.0)] + [
        (("ANG-RSL-FW", "ANG-RSL", "COS-RSL"), 0.5)
    ]
    for bases, factor in order:
        for _, base, _, deg in cols[3]:
            if base in bases:
                x_err = np.where(np.isfinite(x_err), x_err, factor * deg)
    return x_err


def parse_angle_uncertainty(data_set, n_common_columns=None):
    r"""The per-point uncertainty and resolution of the angle, in degrees.

    Returns ``{"angle_err": (array, UncertaintySource), "angle_resolution": (array,
    UncertaintySource)}``, arrays aligned with the rows of the data set, NaN where a
    point has no value (or the data set no such heading).

    - angle_err: ANG-ERR and ANG-ERR-D (the digitizing error), or COS-ERR / COS-ERR-D
      propagated to the angle; several of them are added in quadrature per point.
    - angle_resolution: ANG-RSL-FW, ANG-RSL-HW or ANG-RSL (or COS-RSL propagated to the
      angle), as given: its ``convention`` says whether it is a full or a half width. If a data set has several, the first in column order is
      used and a warning is given.

    The frame is that of the angle column (ANG / COS: LAB; ANG-CM / COS-CM: CM). Units
    ADEG and RAD (and PER-CENT of the angle) are converted; other units raise a
    ValueError. ``n_common_columns`` (count_common_columns) lets the source say COMMON
    or column.
    """
    n = data_set.numrows()
    out = {
        "angle_err": (np.full(n, np.nan), NO_SOURCE),
        "angle_resolution": (np.full(n, np.nan), NO_SOURCE),
    }
    cols = _angle_columns(data_set)
    if cols is None:
        return out
    err_cols = [c for c in cols[3] if c[1] in ANGLE_ERR_HEADINGS]
    rsl_cols = [c for c in cols[3] if c[1] in ANGLE_RESOLUTION_HEADINGS]

    if err_cols:
        frames = {f for _, _, f, _ in err_cols}
        if len(frames) > 1:
            raise ValueError(
                "Angle uncertainty columns in both frames: "
                f"{[data_set.labels[c[0]] for c in err_cols]}"
            )
        out["angle_err"] = (
            _quadrature([deg for _, _, _, deg in err_cols]),
            UncertaintySource(
                source=_source([c[0] for c in err_cols], n_common_columns),
                labels=tuple(data_set.labels[c[0]] for c in err_cols),
                frame=frames.pop(),
                units="degrees",
            ),
        )

    if rsl_cols:
        if len(rsl_cols) > 1:
            warnings.warn(
                f"Several angular resolution columns {[data_set.labels[c[0]] for c in rsl_cols]};"
                f" using {data_set.labels[rsl_cols[0][0]]}"
            )
        i, base, f, deg = rsl_cols[0]
        out["angle_resolution"] = (
            deg,
            UncertaintySource(
                source=_source([i], n_common_columns),
                labels=(data_set.labels[i],),
                frame=f,
                convention=ANGLE_RESOLUTION_HEADINGS[base],
                units="degrees",
            ),
        )
    return out


def _beam_A(data_set):
    beam = parse_beam(data_set)
    if beam is None or not beam[0]:
        return None
    return beam[0]


def _energy_column(data_set, i, label, value, units_out):
    """An incident-energy uncertainty column in the units of the parsed energy (MeV or MeV
    per nucleon, see parse_inc_energy); raises on units it cannot convert."""
    u = str(data_set.units[i]).upper()
    v = np.abs(_raw_column(data_set, i))
    if u == "PER-CENT":
        return np.abs(value) * v / 100.0
    if u in TIME_PER_LENGTH_UNITS:
        return _tof_to_energy(
            data_set, label, v * TIME_PER_LENGTH_UNITS[u], value, units_out
        )
    if u in ENERGY_UNITS_MEV:
        mev = v * ENERGY_UNITS_MEV[u]
        if units_out == "MEV/A":
            A = _beam_A(data_set)
            if A is None:
                raise ValueError(
                    f"{label} in {u} for an energy per nucleon, but the beam's mass number is unknown"
                )
            return mev / A
        return mev
    if u in PER_NUCLEON_ENERGY_UNITS:
        per_nucleon = v * PER_NUCLEON_ENERGY_UNITS[u]
        if units_out == "MEV/A":
            return per_nucleon
        A = _beam_A(data_set)
        if A is None:
            raise ValueError(
                f"{label} in {u} for a total energy, but the beam's mass number is unknown"
            )
        return per_nucleon * A
    raise ValueError(f"Cannot parse {label} in units of {u}")


def _tof_to_energy(data_set, label, dtau, value, units_out):
    """A time-of-flight resolution dtau (seconds per metre of flight path) as an energy
    width at kinetic energy ``value``: with tau = t / L = 1 / v,
    dE = m c^2 gamma^3 beta^3 c dtau (relativistic; per nucleon for MEV/A)."""
    beam = parse_beam(data_set)
    if beam is None or not beam[0]:
        raise ValueError(f"{label} in time per length, but the beam is unknown")
    A, Z = beam
    mass = (
        _NEUTRON_MASS
        if (A, Z) == (1, 0)
        else _PROTON_MASS if (A, Z) == (1, 1) else A * _AMU
    )
    if units_out == "MEV/A":
        mass = mass / A
    gamma = 1.0 + np.abs(value) / mass
    beta = np.sqrt(1.0 - 1.0 / gamma**2)
    return mass * gamma**3 * beta**3 * _C * dtau


def parse_energy_uncertainty(data_set, n_common_columns=None):
    r"""The per-point uncertainty and resolution of the incident energy, in the units of
    parse_inc_energy (MeV, or MeV per nucleon: ``"MEV/A"``).

    Returns ``{"energy_err": (array, UncertaintySource), "energy_resolution": (array,
    UncertaintySource)}``, arrays aligned with the rows of the data set, NaN where a
    point has no value (or the data set no such heading).

    - energy_err: EN-ERR and EN-ERR-DIG (the digitizing error), in quadrature per point.
    - energy_resolution: EN-RSL-FW, EN-RSL-HW or EN-RSL, as given; its ``convention``
      says FW, HW or unspecified (EN-RSL). Several: the first, with a warning.

    The frame is the laboratory (EN). PER-CENT is relative to the energy; energy units
    (MICRO-EV ... GEV) and per-nucleon units (MEV/A, ...) are converted, with the beam's
    mass number (parse_beam) between total and per-nucleon energies; a time-of-flight
    resolution (NSEC/M, MICROSEC/M, MSEC/M: time per metre of flight path) becomes the
    energy width at each point's energy (relativistic, for the beam's mass); other units
    raise a ValueError. ``n_common_columns`` (count_common_columns) lets the source say COMMON
    or column.
    """
    n = data_set.numrows()
    out = {
        "energy_err": (np.full(n, np.nan), NO_SOURCE),
        "energy_resolution": (np.full(n, np.nan), NO_SOURCE),
    }
    err_cols = _heading_columns(data_set, ENERGY_ERR_HEADINGS)
    rsl_cols = _heading_columns(data_set, tuple(ENERGY_RESOLUTION_HEADINGS))
    for i, base, f in err_cols + rsl_cols:
        if f == "CM":
            raise NotImplementedError(
                f"Incident energy {data_set.labels[i]} in the CM frame"
            )
    if not err_cols and not rsl_cols:
        return out
    value, _, units_out = parse_inc_energy(data_set)
    if err_cols:
        out["energy_err"] = (
            _quadrature(
                [
                    _energy_column(data_set, i, b, value, units_out)
                    for i, b, _ in err_cols
                ]
            ),
            UncertaintySource(
                source=_source([i for i, _, _ in err_cols], n_common_columns),
                labels=tuple(data_set.labels[i] for i, _, _ in err_cols),
                frame="LAB",
                units=units_out,
            ),
        )
    if rsl_cols:
        if len(rsl_cols) > 1:
            warnings.warn(
                f"Several incident-energy resolution columns {[data_set.labels[i] for i, _, _ in rsl_cols]};"
                f" using {data_set.labels[rsl_cols[0][0]]}"
            )
        i, base, _ = rsl_cols[0]
        out["energy_resolution"] = (
            _energy_column(data_set, i, base, value, units_out),
            UncertaintySource(
                source=_source([i], n_common_columns),
                labels=(data_set.labels[i],),
                frame="LAB",
                convention=ENERGY_RESOLUTION_HEADINGS[base],
                units=units_out,
            ),
        )
    return out


def parse_point_uncertainties(data_set, n_common_columns=None):
    r"""parse_angle_uncertainty and parse_energy_uncertainty together: ``{field: (array,
    UncertaintySource)}`` for every field of POINT_UNCERTAINTY_FIELDS."""
    out = parse_angle_uncertainty(data_set, n_common_columns)
    out.update(parse_energy_uncertainty(data_set, n_common_columns))
    return out
