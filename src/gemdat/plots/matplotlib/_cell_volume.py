from __future__ import annotations

from typing import TYPE_CHECKING

from ._axes import get_axes

if TYPE_CHECKING:
    import matplotlib.axes
    import matplotlib.figure

    from gemdat.trajectory import Trajectory


def cell_volume(
    *, trajectory: Trajectory, ax: matplotlib.axes.Axes | None = None
) -> matplotlib.figure.Figure | matplotlib.axes.Axes:
    """Plot the cell volume over time.

    Only meaningful for a non-constant (NPT) lattice: use it to see where
    the volume has equilibrated and slice off the part before it.

    Parameters
    ----------
    trajectory : Trajectory
        Input trajectory
    ax : matplotlib.axes.Axes | None
        Draw into this axes instead of a new figure; the axes is then returned.

    Returns
    -------
    fig : matplotlib.figure.Figure | matplotlib.axes.Axes
        Output figure, or `ax` if given.
    """
    fig, ax = get_axes(ax)
    ax.plot(trajectory.cell_volumes, lw=0.5)
    ax.set(title='Volume', xlabel='Time step', ylabel='Volume (Å$^3$)')
    return ax if fig is None else fig
