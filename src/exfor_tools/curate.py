r"""
Library tools for interactively curating data sets from EXFOR
"""

import warnings

import numpy as np
from matplotlib import pyplot as plt

from . import reaction as rxn
from .distribution import AngularDistribution
from .exfor_entry import ExforEntry
from .parsing import quantity_matches, quantity_symbols


# 11848 has an issue https://github.com/afedynitch/x4i3/issues/11
def query_for_entries(
    reaction: rxn.Reaction, quantity: str, disclude=["11848"], **kwargs
):
    """
    Query for entries in the EXFOR database based on projectile, target,
    and quantity.

    reaction: the reaction to query
    quantity: The quantity to query.
    kwargs: Additional keyword arguments for entry parsing (ExforEntry); with
        inverse_kinematics=True the query also finds the inverse coding.

    Returns: A tuple containing successfully parsed entries and failed entries.
    """

    entries = rxn.query_for_reaction(
        reaction, quantity, inverse_kinematics=kwargs.get("inverse_kinematics", False)
    )
    successfully_parsed_entries = {}
    failed_entries = {}

    for entry in entries:
        if entry not in disclude:
            try:
                parsed_entry = ExforEntry(
                    entry,
                    reaction,
                    quantity,
                    **kwargs,
                )
            except Exception as e:
                new_exception = type(e)(f"Error while parsing Entry: {entry}")
                raise new_exception from e
            if (
                len(parsed_entry.failed_parses) == 0
                and len(parsed_entry.measurements) > 0
            ):
                successfully_parsed_entries[entry] = parsed_entry
            elif len(parsed_entry.failed_parses) > 0:
                failed_entries[entry] = parsed_entry

    return successfully_parsed_entries, failed_entries


def find_unique_elements_with_tolerance(arr, tolerance):
    """
    Identify unique elements in an array within a specified tolerance.

    Parameters:
    arr (list or array-like): The input array to process.
    tolerance (float): The tolerance within which elements are considered
        identical.

    Returns:
    unique_elements (list):
    idx_sets (list): a list of sets, each entry corresponding to the indices
        to array that are within tolerance of the corresponding entry in
        unique_elements
    """
    unique_elements = []
    idx_sets = []

    for idx, value in enumerate(arr):
        found = False
        for i, unique_value in enumerate(unique_elements):
            if abs(value - unique_value) <= tolerance:
                idx_sets[i].add(idx)
                found = True
                break

        if not found:
            unique_elements.append(value)
            idx_sets.append({idx})

    return unique_elements, idx_sets


def categorize_measurement_list(measurements, min_num_pts=5, Einc_tol=0.1):
    """
    Categorize a list of measurements by unique incident energy.

    Parameters:
    measurements (list): A list of `AngularDistribution`s
    min_num_pts (int, optional): Minimum number of points for a valid
        measurement group. Default is 5.
    Einc_tol (float, optional): Tolerance for considering energies
        as identical. Default is 0.1.

    Returns:
    sorted_measurements (list): A list of lists, where each sublist contains
        measurements with similar incident energy.
    """
    energies = np.array([m.Einc for m in measurements])
    unique_energies, idx_sets = find_unique_elements_with_tolerance(energies, Einc_tol)
    unique_energies, idx_sets = zip(
        *sorted(zip(unique_energies, idx_sets), reverse=True)
    )

    sorted_measurements = []
    for idx_set in idx_sets:
        group = [measurements[idx] for idx in idx_set]
        sorted_measurements.append(group)

    return sorted_measurements


def categorize_measurements_by_energy(all_entries, min_num_pts=1, Einc_tol=0.1):
    r"""
    Given a dictionary form EXFOR entry number to ExforEntry, grabs all
    and sorts them by energy, concatenating ones that are at the same energy
    """
    measurements = []
    for entry, data in all_entries.items():
        for measurement in data.measurements:
            if measurement.x.shape[0] > min_num_pts:
                measurements.append(measurement)
    return categorize_measurement_list(
        measurements, min_num_pts=min_num_pts, Einc_tol=Einc_tol
    )


class ReactionEntries:
    r"""
    Collects all entries for a given reaction and quantity over
    a range of incident energies
    """

    def __init__(
        self,
        reaction: rxn.Reaction,
        quantity: str,
        vocal=False,
        **kwargs,
    ):
        self.reaction = reaction
        self.quantity = quantity
        self.settings = kwargs
        self.vocal = vocal
        kwargs["vocal"] = self.vocal

        self.entries, self.failed_parses = self.query(**kwargs)

    def query(self, **kwargs):
        if self.vocal:
            print("\n========================================================")
            print(f"Now parsing {self.quantity} for {self.reaction.reaction_string}")
            print("\n========================================================")
        entries, failed_parses = query_for_entries(
            reaction=self.reaction,
            quantity=self.quantity,
            **kwargs,
        )
        if self.vocal:
            print("\n========================================================")
            print(f"Succesfully parsed {len(entries.keys())} entries")
            print(f"Failed to parse {len(failed_parses.keys())} entries:")
            # print_failed_parses(failed_parses)
            print("\n========================================================")

        return entries, failed_parses

    def reattempt_parse(self, entry, parsing_kwargs):
        r"""
        Tries to re-parse a specific entry from failed_parses with specific
        parsing_kwargs. If it works, inserts it into self.entries and removes
        from self.failed_parses
        """
        failed_parse = self.failed_parses[entry]
        new_entry = ExforEntry(
            entry=failed_parse.entry,
            reaction=failed_parse.reaction,
            quantity=failed_parse.quantity,
            parsing_kwargs=parsing_kwargs,
            **self.settings,
        )
        if len(new_entry.failed_parses) == 0 and len(new_entry.measurements) > 0:
            self.entries[entry] = new_entry
            del self.failed_parses[entry]
        elif self.vocal:
            print("Reattempt parse failed")

    def print_failed_parses(self):
        print_failed_parses(self.failed_parses)

    def plot(self, **kwargs):
        measurements_categorized = categorize_measurements_by_energy(self.entries)
        return plot_measurements(
            self.quantity,
            self.reaction,
            measurements_categorized,
            **kwargs,
        )


class MultiQuantityReactionData:
    r"""
    Given a single `Reaction` and a list of quantities, creates a corresponding
    list of `ReactionEntries` objects holding all the ExforEntry objects for
    that`Reaction` and the quantity of interest
    """

    def __init__(
        self,
        reaction: rxn.Reaction,
        quantities: list[str],
        settings: dict,
        vocal=False,
    ):
        self.reaction = reaction
        self.quantities = quantities
        self.settings = settings
        self.vocal = vocal
        self.data = {}

        for quantity in quantities:
            self.data[quantity] = ReactionEntries(
                self.reaction,
                quantity,
                vocal=self.vocal,
                **settings,
            )
        self.post_process_entries()

    def post_process_entries(self):
        r"""
        Handles duplicate entries, cross referencing and metadata.
        Should be called again after any failed parses are handled.
        """
        # handle duplicates between absolute and ratio to Rutherford
        # keeping only ratio; what is removed, and why, is kept in removed_duplicates
        self.removed_duplicates = []
        if set(["dXS/dA", "dXS/dRuth"]).issubset(set(self.quantities)):
            remove_duplicates(
                *self.reaction.target,
                self.data["dXS/dRuth"].entries,
                self.data["dXS/dA"].entries,
                vocal=self.vocal,
                removed=self.removed_duplicates,
            )

        self.data_by_entry = self.cross_reference_entries()
        self.num_data_pts, self.num_measurements = self.number_of_data_pts()

    def to_json(self):
        # TODO
        pass

    def cross_reference_entries(self):
        r"""Builds a dictionary from entry ID to ExforEntry from all of self.data"""
        unique_entries = {}
        for quantity, entries in self.data.items():
            for k, v in entries.entries.items():
                if k in unique_entries:
                    unique_entries[k].append(v)
                else:
                    unique_entries[k] = [v]
        return unique_entries

    def number_of_data_pts(self):
        """return a nested dict of the same structure as self.data but
        with the total number of of data points instead"""
        n_data_pts = {}
        n_measurements = {}
        for quantity, entries in self.data.items():
            n_measurements[quantity] = int(
                np.sum(
                    [
                        len(entry.measurements)
                        for entry_id, entry in entries.entries.items()
                    ]
                )
            )
            n_data_pts[quantity] = int(
                np.sum(
                    [
                        np.sum([m.rows for m in entry.measurements])
                        for entry_id, entry in entries.entries.items()
                    ]
                )
            )

        return n_data_pts, n_measurements


#: angles closer than this (degrees) are the same angle
DUPLICATE_ANGLE_TOL = 0.05
#: share of an absolute set's angles that must be in the ratio set for a duplicate
DUPLICATE_MIN_OVERLAP = 0.8
#: largest relative difference between absolute / ratio and the Rutherford cross
#: section, or the largest relative spread of (absolute / ratio) * sin^4(theta / 2)
DUPLICATE_VALUE_RTOL = 0.05
#: matched angles needed to compare values by the shape alone
DUPLICATE_MIN_MATCHED = 3
_E2 = 1.439964  # e^2 in MeV fm
_AMU = 931.494  # MeV


def _mass(nucleus):
    A, Z = nucleus
    if A > 0:
        return A * _AMU
    import periodictable

    return float(periodictable.elements[Z].mass) * _AMU


def rutherford(theta_deg, frame, E_lab, beam, other):
    r"""The Rutherford cross section (barns / sr) at the angles ``theta_deg`` of the frame
    ``frame`` ("CM" or "LAB"), for a beam ``beam`` (A, Z) of laboratory kinetic energy
    ``E_lab`` (MeV) on ``other`` (A, Z); non-relativistic. None where it cannot be told
    (a laboratory angle with the beam heavier than the target)."""
    mb, mt = _mass(beam), _mass(other)
    E_cm = E_lab * mt / (mb + mt)
    theta = np.radians(np.asarray(theta_deg, dtype=float))
    jac = 1.0
    if frame == "LAB":
        r = mb / mt
        if r >= 1:
            return None
        theta_cm = theta + np.arcsin(r * np.sin(theta))
        jac = (1 + r**2 + 2 * r * np.cos(theta_cm)) ** 1.5 / np.abs(
            1 + r * np.cos(theta_cm)
        )
        theta = theta_cm
    a = beam[1] * other[1] * _E2 / (4 * E_cm)  # fm
    return 0.01 * a**2 / np.sin(theta / 2) ** 4 * jac


def _rutherford_of(m, reaction):
    """The Rutherford cross section at the angles of an AngularDistribution m, or None."""
    if reaction is None or m.y_units != "barns/ster":
        return None
    frame = "CM" if str(m.x_units).startswith("CM") else "LAB"
    target, projectile = tuple(reaction.target), tuple(reaction.projectile)
    beam = tuple(m.beam) if getattr(m, "beam", None) else projectile
    other = target if beam == projectile else projectile
    if not beam[1] or not other[1]:
        return None
    E_lab = m.Einc * (beam[0] if m.Einc_units == "MEV/A" else 1)
    try:
        return rutherford(m.x, frame, E_lab, beam, other)
    except Exception:
        return None


def duplicate_reason(absolute, ratio, reaction=None):
    r"""Why the absolute angular distribution ``absolute`` (dXS/dA) duplicates the ratio
    to Rutherford ``ratio`` (dXS/dRuth) of the same entry, or None if it does not.

    Both must have the same incident energy, excitation energy and angle frame, and at
    least DUPLICATE_MIN_OVERLAP of the absolute set's angles must be angles of the ratio
    set (within DUPLICATE_ANGLE_TOL). Then they are duplicates if they come from the same
    subentry, or if at every matched angle absolute / ratio is the Rutherford cross
    section (for ``reaction``, an exfor_tools Reaction) within DUPLICATE_VALUE_RTOL, or,
    with at least DUPLICATE_MIN_MATCHED matched angles, if absolute / ratio has the
    shape of the Rutherford cross section (1 / sin^4(theta / 2), e.g. a ratio to
    Rutherford normalised otherwise) within DUPLICATE_VALUE_RTOL.
    """
    if not np.isclose(absolute.Einc, ratio.Einc, rtol=1e-6, atol=1e-9):
        return None
    if not np.isclose(absolute.Ex, ratio.Ex, rtol=1e-6, atol=1e-9):
        return None
    if absolute.x_units != ratio.x_units or absolute.rows == 0 or ratio.rows == 0:
        return None
    # pair each absolute point with the closest unused ratio point within the
    # tolerance; repeated angles pair in order
    j = np.zeros(absolute.rows, dtype=int)
    matched = np.zeros(absolute.rows, dtype=bool)
    used = np.zeros(ratio.rows, dtype=bool)
    for i, angle in enumerate(absolute.x):
        d = np.where(used, np.inf, np.abs(ratio.x - angle))
        k = int(np.argmin(d))
        if d[k] <= DUPLICATE_ANGLE_TOL:
            j[i], matched[i], used[k] = k, True, True
    if matched.sum() < DUPLICATE_MIN_OVERLAP * absolute.rows:
        return None
    if absolute.subentry == ratio.subentry:
        return f"same subentry, energy and angles as dXS/dRuth {ratio.subentry}"
    with np.errstate(divide="ignore", invalid="ignore"):
        q = absolute.y[matched] / ratio.y[j[matched]]
        sr = _rutherford_of(absolute, reaction)
        if sr is not None:
            dev = q / sr[matched] - 1
            if np.all(np.isfinite(dev)) and np.max(np.abs(dev)) <= DUPLICATE_VALUE_RTOL:
                return (
                    f"same energy and angles as dXS/dRuth {ratio.subentry}; absolute / ratio"
                    " is the Rutherford cross section"
                )
        c = q * np.sin(np.radians(absolute.x[matched]) / 2) ** 4
    c = c[np.isfinite(c) & (c > 0)]
    if len(c) < DUPLICATE_MIN_MATCHED:
        return None
    if np.max(np.abs(c / np.median(c) - 1)) > DUPLICATE_VALUE_RTOL:
        return None
    return (
        f"same energy and angles as dXS/dRuth {ratio.subentry}; absolute / ratio has"
        " the shape of the Rutherford cross section"
    )


def remove_duplicates(A, Z, entries_ppr, entries_pp, vocal=False, removed=None):
    """Remove absolute cross sections (dXS/dA) that duplicate a ratio to Rutherford
    (dXS/dRuth) of the same entry, keeping the ratio. A measurement is removed only
    if :func:`duplicate_reason` finds a ratio set it duplicates: the same energy and
    angles, from the same subentry or with values in the ratio of the Rutherford cross
    section. An entry left without measurements is removed.

    Nothing is dropped silently: every removal is appended to ``removed`` (a list, if
    given) as a dict (entry, subentry, Einc, Ex, rows, duplicate_of, reason), and a
    warning per entry gives the count. Returns (entries_ppr, entries_pp).
    """
    if removed is None:
        removed = []
    all_dup = []
    for k, v in entries_pp.items():
        vr = entries_ppr.get(k)
        if vr is None:
            continue
        keep = []
        n_removed = 0
        for m in v.measurements:
            reason = None
            for r in vr.measurements:
                reason = duplicate_reason(m, r, getattr(v, "reaction", None))
                if reason is not None:
                    break
            if reason is None:
                keep.append(m)
                continue
            n_removed += 1
            removed.append(
                {
                    "entry": k,
                    "subentry": m.subentry,
                    "Einc": float(m.Einc),
                    "Ex": float(m.Ex),
                    "rows": int(m.rows),
                    "duplicate_of": r.subentry,
                    "reason": reason,
                }
            )
            if vocal:
                print(
                    f"({A},{Z}): removed dXS/dA {m.subentry} at {m.Einc} {m.Einc_units}:"
                    f" {reason}"
                )
        if n_removed:
            warnings.warn(
                f"({A},{Z}) entry {k}: removed {n_removed} of {len(v.measurements)} dXS/dA"
                " measurements that duplicate its dXS/dRuth data"
            )
            v.measurements = keep
            if not keep:
                all_dup.append(k)

    # an entry whose every absolute measurement is a duplicate is removed
    for k in all_dup:
        del entries_pp[k]

    return entries_ppr, entries_pp


def build_measurement_list(
    quantity: str,
    data: dict[tuple[int, int], MultiQuantityReactionData],
    allowed_measurement_quantities=None,
):
    r"""
    Builds a list of measurements from the data dictionary.

    Parameters:
    quantity: str
        The quantity of interest.
    data: dict
        A dictionary mapping target tuples to MultiQuantityReactionData objects.
    allowed_measurement_quantities: list, optional
        A list of allowed measurement
    """
    if allowed_measurement_quantities is None:
        allowed_measurement_quantities = [quantity]

    measurements = []
    for target, data_set in data.items():
        for q in allowed_measurement_quantities:
            for entry_id, entry in data_set.data[q].entries.items():
                for measurement in entry.measurements:
                    measurements.append((entry.reaction, measurement))

    return measurements


def build_measurement_dict(
    quantity: str,
    data: dict[tuple[int, int], MultiQuantityReactionData],
    allowed_measurement_quantities=None,
):
    r"""
    Builds a dictionary of measurements categorized by entry ID.
    The keys are entry IDs, and the values are lists of tuples
    containing the reaction and measurement.

    Parameters:
    quantity: str
        The quantity of interest.
    data: dict
        A dictionary mapping target tuples to MultiQuantityReactionData objects.
    allowed_measurement_quantities: list, optional
        A list of allowed measurement
    """
    if allowed_measurement_quantities is None:
        allowed_measurement_quantities = [quantity]

    measurements = {}
    for target, data_set in data.items():
        for q in allowed_measurement_quantities:
            for entry_id, entry in data_set.data[q].entries.items():
                if entry_id not in measurements:
                    measurements[entry_id] = []
                for measurement in entry.measurements:
                    measurements[entry_id].append((entry.reaction, measurement))

    return measurements


def cross_reference_entry_systematic_err(
    all_data: list[MultiQuantityReactionData],
):
    all_data_by_entry = {}
    for data in all_data:
        for entry_id, entries in data.data_by_entry.items():
            if entry_id in all_data_by_entry:
                all_data_by_entry[entry_id].extend(entries)
            else:
                all_data_by_entry[entry_id] = entries

    sys_norm_err = {}
    for entry_id, data_sets in all_data_by_entry.items():
        norm_errs = []
        for data_set in data_sets:
            for m in data_set.measurements:
                norm_errs.append(m.systematic_norm_err)
            sys_norm_err[entry_id] = norm_errs
    return all_data_by_entry, sys_norm_err


def print_failed_parses(failed_parses):
    for k, v in failed_parses.items():
        print(f"Entry: {k}")
        # report every failed subentry, not just the last one recorded per entry
        failures = getattr(v, "failed_parses_by_subentry", None) or dict(
            [v.failed_parses[k]]
        )
        for subentry, e in failures.items():
            print(subentry, " : ", e)
        print(v.err_analysis)
        for subentry in failures:
            print(v.subentry_err_analysis[subentry])


def plot_measurements(
    quantity,
    reaction,
    measurements_categorized,
    label_kwargs={
        "label_energy_err": False,
        "label_offset": False,
        "label_incident_energy": True,
        "label_excitation_energy": False,
        "label_exfor": True,
    },
    plot_kwargs={},
    n_per_plot=10,
    y_size=10,
):
    latex_title = reaction.reaction_latex
    exfor_quantity = tuple(quantity_matches[quantity][0])
    quantity_symbol = quantity_symbols[exfor_quantity]

    N = len(measurements_categorized)
    num_plots = N // n_per_plot
    left_over = N % n_per_plot
    if left_over > 0:
        num_plots += 1

    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, y_size))
    if not isinstance(axes, np.ndarray):
        axes = [axes]

    for i in range(num_plots):
        idx0 = i * n_per_plot
        if i == num_plots - 1:
            idxf = N
        else:
            idxf = (i + 1) * n_per_plot

        AngularDistribution.plot(
            measurements_categorized[idx0:idxf],
            axes[i],
            data_symbol=quantity_symbol,
            rxn_label=f"${latex_title}$",
            label_kwargs=label_kwargs,
            **plot_kwargs,
        )
    return axes
