r"""
Library tools for parsing EXFOR entries
"""

import re

import numpy as np

from x4i3.exfor_column_parsing import (
    errorSuffix,
    resolutionFWSuffix,
    resolutionHWSuffix,
)

from . import reaction as rxn
from .bibtex import bibtex_article_from_x4bibmetadata
from .db import __EXFOR_DB__
from .distribution import AngularDistribution, Distribution, EnergyDistribution
from .parsing import count_common_columns, quantity_matches, quantity_symbols


def attempt_parse_subentry(MeasurementClass, *args, entry_data=None, **kwargs):
    """Parse one subentry (args[0]); a failure, including reading the meaning of its
    flags from ``entry_data``, is returned for that subentry only."""
    failed_parses = {}
    measurements = []
    try:
        measurements = MeasurementClass.parse_subentry(*args, **kwargs)
        for m in measurements:
            if m.flag is not None and entry_data is not None:
                m.flag_notes = extract_flag_notes(entry_data, args[0])
    except Exception as e:
        measurements = []
        subentry = args[0]
        if kwargs.get("vocal", False):
            print(f"Failed to parse subentry {subentry}:\n\t{e}")
        failed_parses[subentry] = e

    return measurements, dict(failed_parses)


def filter_subentries_energy(data_set, min_num_pts=1, **kwargs):
    return data_set.numrows() >= min_num_pts


def filter_subentries_angular(
    data_set, filter_lab_angle=True, min_num_pts=4, allow_cos=False
):
    angle_labels = [
        l
        for l in data_set.labels
        if (
            "ANG" in l
            and "-NRM" not in l
            and np.all(
                [
                    f not in l
                    for f in errorSuffix + resolutionFWSuffix + resolutionHWSuffix
                ]
            )
        )
    ]
    if allow_cos is True:
        angle_labels += [
            l
            for l in data_set.labels
            if (
                "COS" in l
                and "-NRM" not in l
                and np.all(
                    [
                        f not in l
                        for f in errorSuffix + resolutionFWSuffix + resolutionHWSuffix
                    ]
                )
            )
        ]

    if len(angle_labels) == 0:
        return False
    if min_num_pts is not None:
        if data_set.numrows() < min_num_pts:
            return False
    if filter_lab_angle:
        if "-CM" not in angle_labels[0]:
            return False
    return True


def extract_err_analysis(subentry):
    """The ERR-ANALYS text of a subentry's BIB, as EXFOR writes it (keyword and continuation lines), or "".

    Read from the field itself: x4i3 cannot repr a whole subentry once ``BIB.meta()`` has filled a missing keyword
    (e.g. TITLE) with None, and searching the repr also caught "ERR-ANALYS" inside other keywords' text.
    """
    if subentry is None or "BIB" not in subentry.keys():
        return ""
    bib = subentry["BIB"]
    if dict.get(bib, "ERR-ANALYS") is None:
        return ""
    return repr(bib["ERR-ANALYS"]).rstrip("\n")


_FLAG_NOTE = re.compile(r"\(\s*([-+]?(?:\d+\.?\d*|\.\d+))\s*\)\s*(.*)")


def extract_flag_notes(entry_data, subentry):
    """{flag value: text} from the BIB keyword FLAG of an entry's 001 subentry, overridden by the subentry's own,
    e.g. 10277003: {1.0: "Measurement 1.", 2.0: "Measurement 2.", 3.0: "Measurement 3."}. A note starts with the
    flag value in parentheses at the start of a line ("(1.) ..."); following lines continue it.
    """
    notes = {}
    for key in (subentry[:-3] + "001", subentry):
        sub = entry_data[key] if key in entry_data.keys() else None
        if sub is None or "BIB" not in sub.keys() or "FLAG" not in sub["BIB"].keys():
            continue
        flag = None
        for lines in sub["BIB"]["FLAG"].values():
            for line in lines:
                m = _FLAG_NOTE.match(line.strip())
                if m:
                    flag = float(m.group(1))
                    # EXFOR text sometimes starts with punctuation: "(1.) .THE DATA FROM FIG.1"
                    notes[flag] = m.group(2).strip().lstrip(".,:;- ")
                elif flag is not None and line.strip():
                    notes[flag] += " " + line.strip()
    return notes


class ExforEntry:
    def __init__(
        self,
        entry: str,
        reaction: rxn.Reaction,
        quantity: str,
        Einc_range: tuple = (0, np.inf),
        Ex_range: tuple = (0, np.inf),
        vocal=False,
        MeasurementClass=None,
        elastic_only=False,
        parsing_kwargs={},
        filter_kwargs={},
        inverse_kinematics=False,
    ):
        r"""Einc_range is applied to the incident energy as parse_inc_energy returns it: MeV for ordinary kinematics,
        MeV per nucleon for inverse kinematics (projectile heavier than the target; x_units/Einc_units "MEV/A").
        inverse_kinematics: also take the data sets that code ``reaction`` in inverse kinematics
        (``reaction.inverse()``). Each measurement's ``beam`` (parsing.parse_beam) says which nucleus carried the
        incident energy.
        """
        if "flag" in parsing_kwargs:
            raise ValueError(
                "parsing_kwargs may not set 'flag': the FLAG column is read from the data set"
            )
        self.vocal = vocal
        self.entry = entry
        self.reaction = reaction
        self.Einc_range = Einc_range

        if elastic_only:
            Ex_range = (0, 0)
        self.Ex_range = Ex_range

        self.quantity = quantity
        if MeasurementClass is None:
            if (
                self.quantity == "dXS/dA"
                or self.quantity == "dXS/dRuth"
                or self.quantity == "Ay"
                or self.quantity == "Q"
            ):
                MeasurementClass = AngularDistribution
                self.filter_subentries = filter_subentries_angular
            elif self.quantity == "XS":
                MeasurementClass = EnergyDistribution
                self.filter_subentries = filter_subentries_energy
            else:
                MeasurementClass = Distribution

        self.MeasurementClass = MeasurementClass
        self.exfor_quantities = quantity_matches[quantity]
        self.data_symbol = quantity_symbols[tuple(self.exfor_quantities[0])]

        # parsing
        entry_data = __EXFOR_DB__.retrieve(ENTRY=entry)[entry]
        subentry_ids = entry_data.keys()

        # parse common
        self.meta = None
        self.err_analysis = None
        self.common_labels = []
        self.normalization_uncertainty = 0

        if entry + "001" not in subentry_ids:
            raise ValueError(f"Missing first subentry filter_in entry {entry}")
        elif entry_data[entry + "001"] is not None:
            common_subentry = entry_data[entry + "001"]
            self.meta = common_subentry["BIB"].meta(entry + "001")

            # parse any common errors
            self.err_analysis = extract_err_analysis(common_subentry)
            if "COMMON" in common_subentry.keys():
                common = common_subentry["COMMON"]
                self.common_labels = common.labels

        self.subentry_err_analysis = {}
        for subentry in subentry_ids:
            self.subentry_err_analysis[subentry] = extract_err_analysis(
                entry_data[subentry]
            )

        entry_datasets = entry_data.getDataSets()
        self.subentries = [key[1] for key in entry_datasets.keys()]
        self.measurements = []
        self.failed_parses = {}
        # failed_parses is keyed by entry and so retains only one failure per entry,
        # which loses information when several subentries of one entry fail. Keep the
        # full record alongside it, keyed by subentry.
        self.failed_parses_by_subentry = {}

        for key, data_set in entry_datasets.items():
            # a plain reaction, or the member of a coupled combination ((R1)=(R2)) that matches this query;
            # other combinations (ratios, sums) are skipped
            candidates = rxn.candidate_reactions(data_set)
            if not candidates:
                continue
            x4_reaction = (
                rxn.matching_reaction(
                    self.reaction, data_set, inverse_kinematics=inverse_kinematics
                )
                or candidates[0]
            )

            quantity = list(x4_reaction.quantity)

            if quantity[-1] == "EXP":
                quantity = quantity[:-1]

            # matched reaction
            if (
                quantity in self.exfor_quantities
                and self.filter_subentries(data_set, **filter_kwargs)
                and rxn.is_match(
                    self.reaction, data_set, self.vocal, inverse_kinematics
                )
            ):
                measurements, failed_parses = attempt_parse_subentry(
                    MeasurementClass,
                    key[1],
                    data_set,
                    self.quantity,
                    parsing_kwargs=parsing_kwargs,
                    Einc_range=self.Einc_range,
                    Ex_range=self.Ex_range,
                    elastic_only=elastic_only,
                    vocal=vocal,
                    entry_data=entry_data,
                    n_common_columns=count_common_columns(
                        entry_data, key[1], key[2] if len(key) > 2 else None
                    ),
                )
                for m in measurements:
                    self.measurements.append(m)
                for subentry, e in failed_parses.items():
                    self.failed_parses[key[0]] = (subentry, e)
                    self.failed_parses_by_subentry[subentry] = e

    def bibtex(self):
        if self.meta is None:
            return None
        else:
            return bibtex_article_from_x4bibmetadata(self.meta)

    def plot(
        self,
        ax,
        offsets=None,
        log=True,
        draw_baseline=False,
        baseline_offset=None,
        xlim=[0, 180],
        fontsize=10,
        label_kwargs={
            "label_offset_factor": 2,
            "label_energy_err": False,
            "label_offset": True,
        },
    ):
        self.MeasurementClass.plot(
            self.measurements,
            ax,
            offsets,
            self.data_symbol,
            f"${self.reaction.reaction_latex}$",
            log,
            draw_baseline,
            baseline_offset,
            xlim,
            fontsize,
            label_kwargs,
        )
