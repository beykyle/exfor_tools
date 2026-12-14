from collections import defaultdict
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


def parse_energy_dependent_xs(data_set, data_error_columns=["DATA-ERR"]):
    r"""
    Extract energy dependent quantities (e.g. total cross section, polarization)
    """
    xs = reduce(condenseColumn, [c.getValue(data_set) for c in csDataParserList])
    if xs[1] not in crossSectionUnits + noUnits:
        raise ValueError(
            f"Cannot parse data column with units {xs[1]}, expected one of {crossSectionUnits + noUnits}"
        )
    units = xs[1]
    xs = np.array(xs[2:], dtype=np.float64)

    # parse errors
    xs_err = []
    seen_labels = defaultdict(int)
    for label in data_error_columns:
        # parse error column
        err_parser = X4ColumnParser(
            match_labels=reduce(
                lambda x, y: x + y,
                [label],
            ),
            match_units=crossSectionUnits + percentUnits + noUnits,
        )

        if label not in data_set.labels:
            raise ValueError(f"Subentry does not have a column called {label}")
        else:
            iyerr = [idx for idx, value in enumerate(data_set.labels) if value == label]
            # A label may legitimately repeat: some subentries carry two DATA-ERR
            # columns, one in per-cent and one in absolute units, each mostly null,
            # which together make up the uncertainty. Take them in order, one per
            # occurrence of the label in data_error_columns, rather than refusing.
            occurrence = seen_labels[label]
            seen_labels[label] += 1
            if occurrence >= len(iyerr):
                raise ValueError(
                    f"Requested {occurrence + 1} {label} columns, found {len(iyerr)}"
                )

            err = err_parser.getColumn(iyerr[occurrence], data_set)
            err_units = err[1]
            err_data = np.nan_to_num(np.array(err[2:], dtype=np.float64))
            # convert to same units as data
            if "PER-CENT" in err_units:
                err_data *= xs / 100
            elif err_units != units:
                raise ValueError(
                    f"Attempted to extract error column {err[0]} with incompatible units"
                    f"{err_units} for data column with units {units}"
                )

            xs_err.append(err_data)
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
    The frame of the values is given by :func:`parse_value_frame`.
    """
    data_parser = _differential_data_parser()
    match_idxs = data_parser.allMatches(data_set)
    if len(match_idxs) != 1:
        raise ValueError(f"Expected only one DATA column, found {len(match_idxs)}")
    iy = match_idxs[0]
    data_column = data_parser.getColumn(iy, data_set)
    xs_units = data_column[1]
    xs = np.array(data_column[2:], dtype=np.float64)

    # parse errors
    xs_err = []
    seen_labels = defaultdict(int)
    for label in data_error_columns:
        # parse error column
        err_parser = X4ColumnParser(
            match_labels=reduce(
                lambda x, y: x + y,
                [label],
            ),
            match_units=angDistUnits + percentUnits + noUnits,
        )

        if label not in data_set.labels:
            raise ValueError(f"Subentry does not have a column called {label}")
        else:
            iyerr = [idx for idx, value in enumerate(data_set.labels) if value == label]
            # A label may legitimately repeat: some subentries carry two DATA-ERR
            # columns, one in per-cent and one in absolute units, each mostly null,
            # which together make up the uncertainty. Take them in order, one per
            # occurrence of the label in data_error_columns, rather than refusing.
            occurrence = seen_labels[label]
            seen_labels[label] += 1
            if occurrence >= len(iyerr):
                raise ValueError(
                    f"Requested {occurrence + 1} {label} columns, found {len(iyerr)}"
                )

            err = err_parser.getColumn(iyerr[occurrence], data_set)
            if np.all([x is None for x in err]):
                continue

            err_units = err[1]
            if err_units is None:
                raise ValueError(f"no units given for error column {err[0]}")

            err_data = np.nan_to_num(np.array(err[2:], dtype=np.float64))

            # convert to same units as data
            if "PER-CENT" in err_units:
                err_data *= xs / 100
            elif err_units != xs_units:
                raise ValueError(
                    f"Attempted to extract error column {err[0]} with incompatible units"
                    f"{err_units} for data column {data_column[0]} with units {xs_units}"
                )

            xs_err.append(err_data)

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
        Ex_err = np.zeros_like(Ex)
        return Ex, Ex_err, Ex_units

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
    angle_err = reduce(condenseColumn, [c.getError(data_set) for c in angleParserList])
    missing_err = np.all([a is None for a in angle_err[2:]])
    if not missing_err:
        if angle_err[1] != "degrees":
            raise ValueError(f"Cannot parse angle error in units of {angle_err[1]}")
    angle_err = np.array(
        angle_err[2:],
        dtype=np.float64,
    )
    return angle, angle_err, units


#: incident energies per nucleon (inverse kinematics), to MeV per nucleon; x4i3's energy units do not include them
PER_NUCLEON_ENERGY_UNITS = {
    "KEV/A": 1e-3,
    "MEV/A": 1.0,
    "GEV/A": 1e3,
    "MEV/U": 1.0,
    "GEV/U": 1e3,
}
_INC_ENERGY_LABELS = ["EN" + s for s in variableSuffix]
_INC_ENERGY_ERROR_LABELS = (
    [("EN" + s, 1.0) for s in errorSuffix]
    + [("EN" + s, 0.5) for s in resolutionFWSuffix]
    + [("EN" + s, 1.0) for s in resolutionHWSuffix]
)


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
    projectile's mass number. -RSL/-RES (full width) is halved. NaN if no error column.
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
    Errors come from EN-ERR, EN-RSL/EN-RES (halved) or EN-RSL-HW in per-nucleon units, PER-CENT or a total-energy unit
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
        condenseColumn, [c.getValue(data_set) for c in incidentEnergyParserList]
    )

    Einc_units = Einc_lab[1]
    if Einc_lab[0][-3:] == "-CM":
        raise NotImplementedError("Incident energy in CM frame!")

    Einc_lab = np.array(
        Einc_lab[2:],
        dtype=np.float64,
    )

    Einc_lab_err = reduce(
        condenseColumn, [c.getError(data_set) for c in incidentEnergyParserList]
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
        if len(xs_err) == 0 or np.all([np.allclose(d, 0) for d in xs_err]):
            print(f"Warning: subentry {subentry} has no reported data errors")

    return (
        Einc_lab,
        Einc_lab_err,
        Ex,
        Ex_err,
        xs,
        np.nan_to_num(np.array(xs_err)),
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

    N = data_set.numrows()
    n_err_cols = len(xs_err)
    data_err = np.zeros((n_err_cols, N))
    data = np.zeros((7, N))

    data[:, :] = [
        Einc_lab,
        np.nan_to_num(Einc_lab_err),
        np.nan_to_num(Ex),
        np.nan_to_num(Ex_err),
        angle,
        np.nan_to_num(angle_err),
        xs,
    ]

    if vocal:
        if len(xs_err) == 0 or np.all([np.allclose(d, 0) for d in xs_err]):
            print(f"Warning: subentry {subentry} has no reported data errors")
            xs_err = np.zeros((n_err_cols, N))

    data_err[:, :] = np.nan_to_num(xs_err)

    return (
        data,
        data_err,
        data_error_columns,
        (angle_units, Einc_units, Ex_units, xs_units),
    )
