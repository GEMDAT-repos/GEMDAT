from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..plotly._msd_per_direction import DEFAULT_DIRECTIONS
from ._axes import get_axes

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure
    from numpy.typing import ArrayLike

    from gemdat.trajectory import Trajectory


def msd_per_direction(
    *,
    trajectory: Trajectory,
    directions: dict[str, ArrayLike] | None = None,
    show_shaded: bool = True,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure | matplotlib.axes.Axes:
    """Plot mean squared displacement along directions or within planes.

    Parameters
    ----------
    trajectory : Trajectory
        Input trajectory, typically filtered to the diffusing species
    directions : dict[str, ArrayLike] | None
        Map of trace label to a cartesian direction (one vector) or plane (two
        vectors), passed to [gemdat.trajectory.Trajectory.mean_squared_displacement][].
        Defaults to the x, y and z axes.
    show_shaded : bool
        If True, show standard deviation as shaded area
    ax : matplotlib.axes.Axes | None
        Draw into this axes instead of a new figure; the axes is then returned.

    Returns
    -------
    fig : matplotlib.figure.Figure | matplotlib.axes.Axes
        Output figure, or `ax` if given.
    """
    if directions is None:
        directions = DEFAULT_DIRECTIONS

    fig, ax = get_axes(ax)

    t_values = np.arange(len(trajectory)) * trajectory.time_step_ps

    for label, direction in directions.items():
        msd = trajectory.mean_squared_displacement(direction=direction)
        msd_mean = np.mean(msd, axis=0)
        msd_std = np.std(msd, axis=0)

        (line,) = ax.plot(t_values, msd_mean, label=f'{label} mean')

        if show_shaded:
            ax.fill_between(
                t_values,
                msd_mean - msd_std,
                msd_mean + msd_std,
                color=line.get_color(),
                alpha=0.2,
                label=f'{label} std',
            )

    ax.legend()
    ax.set(
        title='Mean squared displacement per direction',
        xlabel='Time lag (ps)',
        ylabel='MSD (Å$^2$)',
    )

    return ax if fig is None else fig
