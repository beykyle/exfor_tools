import periodictable

from .db import __EXFOR_DB__
from .parsing import quantity_matches


class Reaction:
    """
    Represents a nuclear reaction, including the target nucleus, projectile,
    and either the process or product of the reaction. Optionally, a residual
    nucleus can also be specified.
    """

    def __init__(self, target, projectile, process=None, product=None, residual=None):
        self.target = target
        self.projectile = projectile
        self.process = process
        self.product = product
        self.residual = residual

        if self.process is not None and self.product is not None:
            raise ValueError("Cannot specify both process and product in reaction")

        if self.process is None and self.product is None:
            raise ValueError("Must specify either process or product in reaction")

        if self.process is not None:
            # A process may name a residual, e.g. 56Fe(p,n)56Co: EXFOR writes the
            # outgoing particle as a process code and still identifies the residual.
            residual_latex = (
                get_latex(*self.residual) if self.residual is not None else ""
            )
            residual_symbol = (
                get_exfor_nuclide_symbol(*self.residual)
                if self.residual is not None
                else ""
            )
            self.reaction_latex = (
                f"{get_latex(*self.target)}({get_latex(*self.projectile)},"
                + f"{self.process.lower()}){residual_latex}"
            )
            self.reaction_string = (
                f"{get_exfor_nuclide_symbol(*self.target)}"
                f"({get_exfor_particle_symbol(*self.projectile)},{self.process.lower()})"
                f"{residual_symbol}"
            )
        elif self.residual is None:
            self.reaction_latex = (
                f"{get_latex(*self.target)}({get_latex(*self.projectile)},"
                + f"{get_latex(*self.product)})"
            )
            self.reaction_string = (
                f"{get_exfor_nuclide_symbol(*self.target)}"
                f"({get_exfor_particle_symbol(*self.projectile)},"
                f"{get_exfor_particle_symbol(*self.product)})"
            )
        else:
            self.reaction_latex = (
                f"{get_latex(*self.target)}({get_latex(*self.projectile)},"
                + f"{get_latex(*self.product)}){get_latex(*self.residual)}"
            )
            self.reaction_string = (
                f"{get_exfor_nuclide_symbol(*self.target)}"
                f"({get_exfor_particle_symbol(*self.projectile)},"
                f"{get_exfor_particle_symbol(*self.product)})"
                f"{get_exfor_nuclide_symbol(*self.residual)}"
            )

    def __str__(self):
        if self.process is not None:
            return (
                f"{get_exfor_nuclide_symbol(*self.target)}"
                f"({get_exfor_particle_symbol(*self.projectile)},{self.process})"
                f"{get_exfor_nuclide_symbol(*self.residual) if self.residual is not None else ''}"
            )
        elif self.product is not None:
            return (
                f"{get_exfor_nuclide_symbol(*self.target)}"
                f"({get_exfor_particle_symbol(*self.projectile)},{get_exfor_particle_symbol(*self.product)})"
                f"{get_exfor_nuclide_symbol(*self.residual) if self.residual is not None else ''}"
            )
        else:
            raise ValueError("Could not figure out process or product from reaction")

    def __repr__(self):
        return self.__str__()

    def inverse(self):
        """The same reaction coded in inverse kinematics, target and projectile swapped: p + 20O elastic,
        ``Reaction((20, 8), (1, 1), process="EL")``, becomes ``Reaction((1, 1), (20, 8), process="EL")``, which EXFOR
        writes 1-H-1(8-O-20,EL)1-H-1. Defined for a process (EL, INL, NON, TOT, ...) whose residual, if named, is
        the target; an outgoing particle or another residual has no single inverse coding.
        """
        if self.process is None or self.residual not in (None, self.target):
            raise ValueError(f"{self} has no single inverse-kinematics coding")
        residual = None if self.residual is None else self.projectile
        return Reaction(
            self.projectile, self.target, process=self.process, residual=residual
        )

    def __eq__(self, other):
        if not isinstance(other, Reaction):
            return NotImplemented
        return (
            self.target == other.target
            and self.projectile == other.projectile
            and self.process == other.process
            and self.product == other.product
            and self.residual == other.residual
        )

    def __hash__(self):
        return hash(
            (
                self.target,
                self.projectile,
                self.process,
                self.product,
                self.residual,
            )
        )


#: EXFOR's codes for the light projectiles; anything heavier is written Z-SYM-A (e.g. 9-F-17)
_LIGHT_PROJECTILES = {
    (1, 0): "N",
    (1, 1): "P",
    (2, 1): "D",
    (3, 1): "T",
    (3, 2): "HE3",
    (4, 2): "A",
}


def get_exfor_projectile_symbol(A, Z):
    """The projectile (or outgoing particle) as EXFOR's index writes it: ``N``, ``P``, ``D``, ``T``, ``HE3``, ``A``, or
    ``Z-SYM-A`` for a heavy ion (inverse kinematics, e.g. ``9-F-17`` in ``1-H-1(9-F-17,NON)``).
    """
    if (A, Z) in _LIGHT_PROJECTILES:
        return _LIGHT_PROJECTILES[(A, Z)]
    return f"{Z}-{periodictable.elements[Z].symbol.upper()}-{A}"


def get_exfor_target_symbol(A, Z):
    """The target as EXFOR's index writes it: always ``SYM-A`` (``H-1`` for a proton target, ``C-0`` natural)."""
    return f"{periodictable.elements[Z].symbol}-{A}"


def get_exfor_reaction_query(reaction: Reaction):
    """
    Constructs an EXFOR reaction query string based on the given reaction.

    Parameters:
        reaction (Reaction): The reaction object containing target, projectile,
            and process or product information.

    Returns:
        str: A formatted string representing the EXFOR reaction query.

    Raises:
        ValueError: If neither process nor product can be determined from the
            reaction.
    """
    projectile = get_exfor_projectile_symbol(*reaction.projectile)
    if reaction.process is not None:
        prod = reaction.process.upper()
    elif reaction.product is not None:
        # outgoing particles are coded like projectiles (N, P, D, T, HE3, A, Z-SYM-A)
        prod = get_exfor_projectile_symbol(*reaction.product)
    else:
        raise ValueError("Could not figure out process or product from reaction")

    return f"{projectile},{prod}"


def query_for_reaction(
    reaction: Reaction, quantity: str, inverse_kinematics: bool = False
):
    """
    Queries the EXFOR database for entries matching the given reaction
        and quantity.

    Parameters:
        reaction (Reaction): The reaction object to query
        quantity (str): The quantity to query
        inverse_kinematics (bool): also the entries that code the reaction in
            inverse kinematics (``reaction.inverse()``, e.g. 1-H-1(8-O-20,EL) for
            p + 20O elastic)

    Returns:
        list: A list of keys representing the matching entries in the EXFOR
            database.
    """
    exfor_quantity = quantity_matches[quantity][0][0]
    codings = [reaction] + ([reaction.inverse()] if inverse_kinematics else [])
    entries = {}
    for r in codings:
        entries.update(
            __EXFOR_DB__.query(
                quantity=exfor_quantity,
                target=get_exfor_target_symbol(*r.target),
                projectile=get_exfor_projectile_symbol(*r.projectile),
                reaction=get_exfor_reaction_query(r),
            )
        )
    return entries.keys()


#: Columns by which a data set states which residual excitation it covers. Some
#: resolve it to a single level -- E-LVL, E-EXC, LVL-NUMB -- and some only bound it,
#: EXFOR spelling the bound E-LVL-MAX, E-EXC-MAX or E-EXC-MX-A. All are matched here,
#: so the fragments below are deliberately prefixes.
EXCITATION_COLUMN_FRAGMENTS = ("E-LVL", "E-EXC", "LVL-NUMB")


def specifies_excitation(subentry) -> bool:
    """Whether a data set states the residual excitation it covers.

    True both when the excitation is resolved to one level and when it is merely
    bounded, in which case the data set is summed over every level below the bound --
    the ground state plus whatever low-lying levels the experiment could not separate.
    The two are not the same thing, and this predicate deliberately does not
    distinguish them: the published nucleon-nucleus corpora count both as elastic,
    with bounds running from 30 keV on 93Nb up to 800 keV. A caller that needs the
    ground state alone must check for a resolved column itself.
    """
    return any(
        any(fragment in label for fragment in EXCITATION_COLUMN_FRAGMENTS)
        for label in subentry.labels
    )


def candidate_reactions(subentry) -> list:
    """The single reactions a data set may be matched by.

    A plain reaction is itself. A *coupled* combination, ``((R1)=(R2))``, codes one data set two equivalent ways --
    e.g. ``((1-H-1(9-F-17,NON),SIG)=(9-F-17(P,NON),SIG))``, inverse and forward kinematics of one measurement -- so
    each of its members is a candidate. Other combinations (ratios, sums, products) are not one reaction and give none.
    """
    from x4i3.exfor_reactions import X4Reaction

    r = subentry.reaction[0]
    if isinstance(r, X4Reaction):
        return [r]
    members = getattr(r, "reaction_list", None) or []
    # coupled only if the combination's operators are just "=" and parentheses: a mixed expression such as
    # ((R)=((R1)+(R2))) or ((R1/R2))=(R3) relates a sum or a ratio, and none of its members is the data set
    operators = {x for x in getattr(r, "data", []) if isinstance(x, str)}
    if (
        members
        and "=" in operators
        and operators <= {"(", ")", "="}
        and all(isinstance(m, X4Reaction) for m in members)
    ):
        return list(members)
    return []


def matching_reaction(
    reaction: Reaction, subentry, vocal=False, inverse_kinematics=False
):
    """The member of ``candidate_reactions(subentry)`` that matches ``reaction`` (or, with ``inverse_kinematics``,
    its inverse coding ``reaction.inverse()``), or None."""
    codings = [reaction] + ([reaction.inverse()] if inverse_kinematics else [])
    for r in candidate_reactions(subentry):
        if any(_is_match_one(c, r, subentry) for c in codings):
            return r
    return None


def is_match(reaction: Reaction, subentry, vocal=False, inverse_kinematics=False):
    """Checks if the reaction matches a given subentry (any member of a coupled reaction).

    Args:
        subentry: The subentry to match against.
        vocal (bool, optional): If True, provides verbose output. Defaults to False.
        inverse_kinematics (bool, optional): also match the reaction coded in
            inverse kinematics (``reaction.inverse()``). Defaults to False.

    Returns:
        bool: True if the reaction matches the subentry, False otherwise.
    """
    return matching_reaction(reaction, subentry, vocal, inverse_kinematics) is not None


def _is_match_one(reaction: Reaction, x4_reaction, subentry):
    # A chemical compound (e.g. 14-SI-OXI, SiO2) parses with the element's Z and the natural-target sentinel; it is
    # not the element and must not match a query for it.
    if type(x4_reaction.targ).__name__ == "X4ChemicalCompound":
        return False
    target = (x4_reaction.targ.getA(), x4_reaction.targ.getZ())
    projectile = (
        x4_reaction.proj.getA(),
        x4_reaction.proj.getZ(),
    )

    # EXFOR Nat targets can show up as -3000 for some reason, so we need to check for that
    if target[0] == -3000:
        target = (0, target[1])

    if target != reaction.target or projectile != reaction.projectile:
        return False

    product = x4_reaction.products[0]

    if isinstance(product, str):
        if reaction.process is None:
            return False
        process = reaction.process.upper()
        if product != process:
            # The EXFOR dictionary defines SCT as "Total scattering (elastic +
            # inelastic)". Summed over everything, that is not elastic scattering and
            # must not satisfy a query for it. But many measurements are written as
            # (n,SCT) against an excitation column rather than being split into (n,EL)
            # and (n,INL): either resolved to a level, whose ground state *is* elastic,
            # or bounded above by a few tens to a few hundred keV, which is the ground
            # state plus the low-lying levels the experiment could not separate. Both
            # match, leaving the excitation-energy filter to select the channel where
            # the data set resolves one -- so a caller wanting only the elastic channel
            # must pass elastic_only=True, which forces Ex_range to (0, 0). A data set
            # that only bounds its excitation has no column for that filter to act on
            # and is admitted whole; see specifies_excitation.
            if not (
                process == "EL" and product == "SCT" and specifies_excitation(subentry)
            ):
                return False
    else:
        product = (product.getA(), product.getZ())
        if product != reaction.product:
            return False

    if x4_reaction.residual is None:
        return reaction.residual is None
    else:
        residual = (
            x4_reaction.residual.getA(),
            x4_reaction.residual.getZ(),
        )
        # the residual of a natural target carries the same -3000 sentinel as the
        # target, and must be normalized the same way, or no elastic scattering data
        # set on a natural target will ever match
        if residual[0] == -3000:
            residual = (0, residual[1])

        if reaction.residual is None:
            # A caller that named neither a residual nor a scattering process has not
            # asked for this channel; returning a mismatch is the answer, not raising.
            return (
                reaction.process is not None
                and reaction.process.upper() in ["EL", "INL", "SCT"]
                and residual == reaction.target
            )

        return residual == reaction.residual


def get_exfor_nuclide_symbol(A, Z):
    """
    Returns the symbol for a nucleus in the target or residual slot of an EXFOR
    reaction string (SF1 and SF4), as the x4i3 index spells it in its ``target``
    column: ``Sym-A``, e.g. ``H-1``, ``He-4``, ``Fe-56``, or ``Fe-0`` for a
    natural target. Light-particle codes are never used here, so a proton target
    is ``H-1``, not ``P``.

    Params:
        A: Mass number (0 for a natural target).
        Z: Atomic number.
    Returns:
        EXFOR nuclide symbol.
    Raises:
        ValueError: If Z is 0. A neutron is not a target or residual nucleus,
            and ``N-1`` would be read as nitrogen.
    """
    if Z == 0:
        raise ValueError(
            f"(A, Z) = ({A}, {Z}) has no EXFOR target or residual symbol: "
            "a neutron cannot be a target or residual nucleus"
        )
    return get_exfor_target_symbol(A, Z)


def get_exfor_particle_symbol(A, Z):
    """
    Returns the particle symbol used in reaction labels (He-3, not EXFOR's HE3; heavy nuclei SYM-A). Queries use
    get_exfor_projectile_symbol / get_exfor_target_symbol, which follow the EXFOR index. Targets and residuals in
    labels use get_exfor_nuclide_symbol (a proton target is H-1, not P).

    Params:
        A: Mass number.
        Z: Atomic number.
    Returns:
        EXFOR particle symbol.
    """
    exfor_particle_symbols = {
        (1, 0): "N",
        (1, 1): "P",
        (2, 1): "D",
        (3, 1): "T",
        (4, 2): "A",
    }
    if (A, Z) in exfor_particle_symbols:
        return exfor_particle_symbols[(A, Z)]
    else:
        return f"{periodictable.elements[Z].symbol}-{A}"


def get_latex(A, Z, Ex=None):
    """
    Returns the LaTeX representation of a nucleus.

    Params:
        A: Mass number.
        Z: Atomic number.
        Ex: Excitation energy (optional).
    Returns:
        LaTeX string.
    """
    if (A, Z) == (1, 0):
        return "n"
    elif (A, Z) == (1, 1):
        return "p"
    elif (A, Z) == (2, 1):
        return "d"
    elif (A, Z) == (3, 1):
        return "t"
    elif (A, Z) == (4, 2):
        return r"\alpha"
    if A == 0:
        A = r"\text{nat}"

    if Ex is None:
        return f"^{{{A}}} \\rm{{{periodictable.elements[Z]}}}"
    else:
        ex = f"({float(Ex):1.3f})"
        return f"^{{{A}}} \\rm{{{periodictable.elements[Z]}}}({ex})"
