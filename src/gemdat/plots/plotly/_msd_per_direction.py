from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go

from gemdat.plots._shared import hex2rgba

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from gemdat.trajectory import Trajectory

DEFAULT_DIRECTIONS: dict[str, ArrayLike] = {
    'x': (1, 0, 0),
    'y': (0, 1, 0),
    'z': (0, 0, 1),
}


def msd_per_direction(
    *,
    trajectory: Trajectory,
    directions: dict[str, ArrayLike] | None = None,
) -> go.Figure:
    """Plot mean squared displacement along directions or within planes.

    Parameters
    ----------
    trajectory : Trajectory
        Input trajectory, typically filtered to the diffusing species
    directions : dict[str, ArrayLike] | None
        Map of trace label to a cartesian direction (one vector) or plane (two
        vectors), passed to [gemdat.trajectory.Trajectory.mean_squared_displacement][].
        Defaults to the x, y and z axes.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Output figure
    """
    if directions is None:
        directions = DEFAULT_DIRECTIONS

    fig = go.Figure()

    colorway = fig.layout['template']['layout']['colorway']
    t_values = np.arange(len(trajectory)) * trajectory.time_step_ps

    for i, (label, direction) in enumerate(directions.items()):
        color_hex = colorway[i % len(colorway)]
        color_rgba = hex2rgba(color_hex, opacity=0.3)

        msd = trajectory.mean_squared_displacement(direction=direction)
        msd_mean = np.mean(msd, axis=0)
        msd_std = np.std(msd, axis=0)

        fig.add_trace(
            go.Scatter(
                x=t_values,
                y=msd_mean + msd_std,
                mode='lines',
                line={'width': 0},
                legendgroup=label,
                showlegend=False,
                zorder=0,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t_values,
                y=msd_mean - msd_std,
                fillcolor=color_rgba,
                mode='none',
                legendgroup=label,
                showlegend=False,
                fill='tonexty',
                zorder=0,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=t_values,
                y=msd_mean,
                name=f'{label} mean+std',
                line_color=color_hex,
                mode='lines',
                line={'width': 3},
                legendgroup=label,
                zorder=1,
            )
        )

    fig.update_layout(
        title='Mean squared displacement per direction',
        xaxis_title='Time lag (ps)',
        yaxis_title=r'MSD (Å<sup>2</sup>)',
    )

    return fig
