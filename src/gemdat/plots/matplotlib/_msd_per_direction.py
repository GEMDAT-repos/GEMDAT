from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._axes import get_axes

if TYPE_CHECKING:
    from collections.abc import Sequence

    import matplotlib.axes
    import matplotlib.figure

    from gemdat.trajectory import Trajectory


def msd_per_direction(
    *,
    trajectory: Trajectory,
    directions: Sequence[str] = ('x', 'y', 'z'),
    show_shaded: bool = True,
    ax: matplotlib.axes.Axes | None = None,
) -> matplotlib.figure.Figure | matplotlib.axes.Axes:
    """Plot mean squared displacement per box axis or plane.

    Parameters
    ----------
    trajectory : Trajectory
        Input trajectory, typically filtered to the diffusing species
    directions : Sequence[str]
        Cartesian axes of the simulation box, one trace each: `'x'` for the MSD
        along x, `'xy'` for the MSD in the xy plane, etc. Defaults to x, y and z.
    show_shaded : bool
        If True, show standard deviation as shaded area
    ax : matplotlib.axes.Axes | None
        Draw into this axes instead of a new figure; the axes is then returned.

    Returns
    -------
    fig : matplotlib.figure.Figure | matplotlib.axes.Axes
        Output figure, or `ax` if given.
    """
    fig, ax = get_axes(ax)

    t_values = np.arange(len(trajectory)) * trajectory.time_step_ps

    for label in directions:
        msd = trajectory.mean_squared_displacement(axes=label)
        msd_mean = np.mean(msd, axis=0)
        msd_std = np.std(msd, axis=0)

        (line,) = ax.plot(t_values, msd_mean, label=f'{label} mean+std')

        if show_shaded:
            ax.fill_between(
                t_values,
                msd_mean - msd_std,
                msd_mean + msd_std,
                color=line.get_color(),
                alpha=0.2,
            )

    ax.legend()
    ax.set(
        title='Mean squared displacement per direction',
        xlabel='Time lag (ps)',
        ylabel='MSD (Å$^2$)',
    )

    return ax if fig is None else fig
