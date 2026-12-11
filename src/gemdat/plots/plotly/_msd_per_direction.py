from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import plotly.graph_objects as go

from gemdat.plots._shared import hex2rgba

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gemdat.trajectory import Trajectory


def msd_per_direction(
    *,
    trajectory: Trajectory,
    directions: Sequence[str] = ('x', 'y', 'z'),
) -> go.Figure:
    """Plot mean squared displacement per box axis or plane.

    Parameters
    ----------
    trajectory : Trajectory
        Input trajectory, typically filtered to the diffusing species
    directions : Sequence[str]
        Cartesian axes of the simulation box, one trace each: `'x'` for the MSD
        along x, `'xy'` for the MSD in the xy plane, etc. Defaults to x, y and z.

    Returns
    -------
    fig : plotly.graph_objects.Figure
        Output figure
    """
    fig = go.Figure()

    colorway = fig.layout['template']['layout']['colorway']
    t_values = np.arange(len(trajectory)) * trajectory.time_step_ps

    for i, label in enumerate(directions):
        color_hex = colorway[i % len(colorway)]
        color_rgba = hex2rgba(color_hex, opacity=0.3)

        msd = trajectory.mean_squared_displacement(axes=label)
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
