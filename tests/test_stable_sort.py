"""Points at the same angle keep their EXFOR row order.

The points of a measurement are sorted by angle. With numpy's default (unstable) sort,
points tabulated twice at one angle could come out in either order, so which of them a
downstream index (a dropped point, a run) referred to depended on the sort. The sort is
stable, so tied points keep the order of their EXFOR rows.

- 20502002 (n + 12C elastic): 161.623 deg twice at 2.936 and at 2.977 MeV, and
  94.761 deg twice at 2.936 MeV; the default sort swapped these pairs.
- 20391003 (n + natSi elastic, 5.75 MeV): 180 deg twice.
- D0329002 (p + 20Ne elastic): repeated angles at several energies.
"""

import numpy as np
import pytest

from exfor_tools import ExforEntry
from exfor_tools.db import __EXFOR_DB__
from exfor_tools.parsing import parse_angle, parse_differential_data, parse_inc_energy
from exfor_tools.reaction import Reaction


@pytest.mark.parametrize(
    "entry,subentry,target,projectile",
    [
        ("20502", "20502002", (12, 6), (1, 0)),
        ("20391", "20391003", (0, 14), (1, 0)),
        ("D0329", "D0329002", (20, 10), (1, 1)),
    ],
)
def test_tied_points_keep_row_order(entry, subentry, target, projectile):
    e = ExforEntry(
        entry,
        Reaction(target=target, projectile=projectile, process="EL"),
        "dXS/dA",
        elastic_only=True,
        filter_kwargs={"filter_lab_angle": False, "allow_cos": True, "min_num_pts": 5},
    )
    ds = next(
        d
        for k, d in __EXFOR_DB__.retrieve(ENTRY=entry)[entry].getDataSets().items()
        if k[1] == subentry
    )
    angle, E = parse_angle(ds)[0], parse_inc_energy(ds)[0]
    value = parse_differential_data(ds, data_error_columns=[])[0]  # in row order
    ties = 0
    for m in e.measurements:
        if m.subentry != subentry:
            continue
        rows = np.isclose(E, m.Einc)
        for x in np.unique(m.x):
            if np.count_nonzero(m.x == x) > 1:
                ties += 1
                assert np.array_equal(m.y[m.x == x], value[rows & (angle == x)])
    assert ties > 0
