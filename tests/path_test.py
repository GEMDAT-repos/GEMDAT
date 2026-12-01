from __future__ import annotations

import numpy as np
from numpy.testing import assert_allclose

from gemdat.path import Pathway


def test_wrapped_sites_non_cubic_dims():
    path = Pathway(
        sites=[(1, 5, 7), (4, 6, 8), (5, 13, 17)],
        energy=[0.0, 0.0, 0.0],
        dims=(4, 6, 8),
    )

    assert path.wrapped_sites() == [(1, 5, 7), (0, 0, 0), (1, 1, 1)]


def test_frac_sites_non_cubic_dims():
    path = Pathway(
        sites=[(28, 14, 14), (1, 15, 20)],
        energy=[0.0, 0.0],
        dims=(28, 14, 14),
    )

    frac = path.frac_sites()
    assert np.all(frac >= 0)
    assert np.all(frac < 1)
    assert_allclose(
        frac,
        [
            [0.5 / 28, 0.5 / 14, 0.5 / 14],
            [1.5 / 28, 1.5 / 14, 6.5 / 14],
        ],
    )
