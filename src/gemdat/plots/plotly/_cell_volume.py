from __future__ import annotations

from typing import TYPE_CHECKING

import plotly.graph_objects as go

if TYPE_CHECKING:
    from gemdat.trajectory import Trajectory


def cell_volume(*, trajectory: Trajectory) -> go.Figure:
    """Plot the cell volume over time.

    Only meaningful for a non-constant (NPT) lattice: use it to see where
    the volume has equilibrated and slice off the part before it.

    Parameters
    ----------
    trajectory : Trajectory
        Input trajectory

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Output figure
    """
    fig = go.Figure(go.Scatter(y=trajectory.cell_volumes, mode='lines', name='Volume'))
    fig.update_layout(
        title='Volume', xaxis_title='Time step', yaxis_title='Volume (Å<sup>3</sup>)'
    )
    return fig
