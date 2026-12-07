from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Optional, Sequence

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.ndimage import gaussian_filter
from skimage import measure

if TYPE_CHECKING:
    from pymatgen.core import Lattice, Structure

    from gemdat.jumps import Jumps
    from gemdat.path import Pathway
    from gemdat.volume import Volume


def plot_lattice_vectors(lattice: Lattice, *, fig: go.Figure):
    """Plot lattice using plotly.

    Parameters
    ----------
    lattice : Lattice
        Input lattice
    fig : plotly.graph_objects.Figure
        Plotly figure to add traces to
    """
    org = lattice.get_cartesian_coords([0.0, 0.0, 0.0])
    a = lattice.get_cartesian_coords([1.0, 0.0, 0.0])
    b = lattice.get_cartesian_coords([0.0, 1.0, 0.0])
    c = lattice.get_cartesian_coords([0.0, 0.0, 1.0])
    abc = a + b + c

    for i, (start, stop) in enumerate(
        (
            (org, a),
            (org, b),
            (org, c),
            (a, a + b),
            (a, a + c),
            (b, b + a),
            (b, b + c),
            (c, c + a),
            (c, c + b),
            (abc, abc - a),
            (abc, abc - b),
            (abc, abc - c),
        )
    ):
        color = ('red', 'blue', 'green', 'black')[min(i, 3)]
        width = (5, 5, 5, 1)[min(i, 3)]

        fig.add_trace(
            go.Scatter3d(
                x=(start[0], stop[0]),
                y=(start[1], stop[1]),
                z=(start[2], stop[2]),
                mode='lines',
                name=None,
                line={'color': color, 'width': width},
                showlegend=False,
            )
        )


def plot_3d_points(
    points: np.ndarray,
    labels: Sequence,
    *,
    fig: go.Figure,
    point_size: int = 5,
    colors: Optional[dict[str, str]] = None,
    occupancies: Optional[Sequence[float]] = None,
):
    """Plot points using plotly.

    Parameters
    ----------
    points : np.ndarray
        Input points
    labels : Sequence
        Labels for points. Length must match points.
    fig : plotly.graph_objects.Figure
        Plotly figure to add traces to
    point_size : int, optional
        Size of the points
    colors: dict, optional
        Mapping of colors for the each label.
        See the following link for a list of accepted colours:
        https://developer.mozilla.org/en-US/docs/Web/CSS/named-color
    occupancies : Sequence[float], optional
        Site occupancies, one per point. When given, the occupancy is shown in
        the hover tooltip and summarised in the legend entry of each label.
    """
    assert len(points) == len(labels)
    if occupancies is not None:
        assert len(points) == len(occupancies)

    unique_labels = list(dict.fromkeys(labels))

    if not colors:
        # Labels are categorical (one per species / Wyckoff site), so use a
        # qualitative palette of distinct hues rather than sampling a continuous
        # colorscale -- the latter puts a few categories close together (e.g. the
        # magenta-to-red end of 'rainbow') and they read as shades of one colour.
        palette = px.colors.qualitative.Plotly
        colors = {label: palette[i % len(palette)] for i, label in enumerate(unique_labels)}

    # Summarise occupancy per label for the legend: append the shared value when
    # all sites of a label agree (and it is not 1), or the mean prefixed with '~'
    # when they differ. Full occupancy is left implicit.
    legend_names = {label: str(label) for label in unique_labels}
    if occupancies is not None:
        occ_arr = np.asarray(occupancies, dtype=float)
        for label in unique_labels:
            occ = occ_arr[[lab == label for lab in labels]]
            if np.allclose(occ, occ[0]):
                if not np.isclose(occ[0], 1.0):
                    legend_names[label] = f'{label} ({occ[0]:.2f})'
            else:
                legend_names[label] = f'{label} (~{occ.mean():.2f})'

    # Show a single legend entry per label and tie every point of that label to
    # the same legendgroup, so clicking the legend toggles the whole species.
    seen_labels: set = set()

    for i, (x, y, z) in enumerate(points):
        label = labels[i]
        color = colors[label]
        show_in_legend = label not in seen_labels
        seen_labels.add(label)

        # Occupancy is shown on hover only, so full-occupancy sites keep their
        # original markers-only look.
        hovertext = str(label)
        if occupancies is not None:
            hovertext = f'{label}<br>occupancy: {occupancies[i]:.2f}'

        fig.add_trace(
            go.Scatter3d(
                x=[x],
                y=[y],
                z=[z],
                mode='markers',
                name=legend_names[label],
                legendgroup=label,
                marker={'size': point_size, 'color': color, 'line': {'width': 2.5}},
                showlegend=show_in_legend,
                hovertext=[hovertext],
                hovertemplate='%{hovertext}<extra></extra>',
            )
        )


def plot_structure(structure: Structure, *, lattice: Lattice | None = None, fig: go.Figure):
    """Plot structure using plotly.

    Parameters
    ----------
    structure : Structure
        Input structure
    lattice : Lattice | None
        If specified, use this lattic instead of `structure.lattice`.
    fig : plotly.graph_objects.Figure
        Plotly figure to add traces too
    """
    if lattice:
        cart_coords = lattice.get_cartesian_coords(structure.frac_coords)
        plot_lattice_vectors(lattice, fig=fig)
    else:
        cart_coords = structure.cart_coords
        plot_lattice_vectors(structure.lattice, fig=fig)

    # `num_atoms` is the total occupancy of the site composition (1.0 for
    # ordinary, fully-occupied structures).
    occupancies = [site.species.num_atoms for site in structure]

    plot_3d_points(cart_coords, labels=structure.labels, occupancies=occupancies, fig=fig)


def plot_volume(
    volume: Volume,
    *,
    fig: go.Figure,
    lattice: Lattice | None = None,
    levels: int = 3,
    isovals: Sequence[float] | None = None,
    colorscale: str = 'Turbo',
    opacity: tuple[float, float] = (0.15, 0.6),
):
    """Plot volume as nested isosurfaces on a continuous color scale.

    Parameters
    ----------
    volume : Volume
        Input volume
    fig : plotly.graph_objects.Figure
        Plotly figure to add traces too
    lattice : Lattice | None
        Use this lattice instead of `Volume.lattice`
    levels : int, optional
        Number of isosurfaces, log-spaced between 0.007 and 0.25 of the maximum density
    isovals : Sequence[float] | None, optional
        Explicit isosurface levels as fraction of the maximum density, overrides `levels`
    colorscale : str, optional
        Plotly colorscale, each surface is colored by its density on a log scale, so
        log-spaced levels spread evenly over it
    opacity : tuple[float, float], optional
        Opacity of the lowest and highest isosurface, interpolated in between
    """
    if lattice is None:
        lattice = volume.lattice

    data = volume.data
    data = gaussian_filter(data, sigma=1.0)

    if isovals is None:
        isovals = np.geomspace(0.007, 0.25, levels)
    isovals = np.sort(isovals) * np.max(data)
    alphas = np.linspace(*opacity, len(isovals))

    for i, (isoval, alpha) in enumerate(zip(isovals, alphas)):
        verts, faces, *_ = measure.marching_cubes(data, level=isoval)

        # Transform verts to cartesian system
        verts = (verts + 0.5) / np.array(data.shape)
        cart_verts = lattice.get_cartesian_coords(verts)

        # Tie every isosurface to the same legendgroup and only show one legend
        # entry, so clicking it toggles the whole density at once.
        fig.add_trace(
            go.Mesh3d(
                x=cart_verts[:, 0],
                y=cart_verts[:, 1],
                z=cart_verts[:, 2],
                i=faces[:, 0],
                j=faces[:, 1],
                k=faces[:, 2],
                intensity=np.full(len(verts), np.log10(isoval)),
                coloraxis='coloraxis',
                name='Density',
                legendgroup='density',
                opacity=alpha,
                showlegend=i == 0,
            )
        )

    # Plotly has no log colorbar, so put log-axis ticks (1, 2, 5, 10, ...) on the log10 scale
    lo, hi = isovals[0], isovals[-1]
    decades = 10.0 ** np.arange(np.floor(np.log10(lo)), np.ceil(np.log10(hi)) + 1)
    ticks = [tick for tick in np.outer(decades, (1, 2, 5)).ravel() if lo <= tick <= hi]

    fig.update_layout(
        coloraxis={
            'colorscale': colorscale,
            'cmin': np.log10(isovals[0]),
            'cmax': np.log10(isovals[-1]),
            'colorbar': {
                'title': {'text': 'density', 'side': 'right'},
                'tickvals': np.log10(ticks),
                'ticktext': [f'{val:g}' for val in ticks],
            },
        }
    )


def plot_paths(
    paths: Pathway | Collection[Pathway],
    *,
    lattice: Lattice,
    fig: go.Figure,
):
    """Ploth paths over free energy.

    Arguments
    ---------
    paths : Pathway | Collection[Pathway]
        Pathway object containing the energy along the path, or list of Pathways
    lattice : Lattice
        Input lattice for coordinate transformations
    fig : plotly.graph_objects.Figure
        Plotly figure to add paths too
    """
    if not isinstance(paths, Collection):
        paths = (paths,)

    path, *other_paths = paths

    x_path, y_path, z_path = lattice.get_cartesian_coords(path.frac_sites()).T

    for idx, path in enumerate(paths):
        if idx == 0:
            name = 'Optimal path'
            size = 6
            color = 'teal'
        else:
            name = f'Alternative {idx + 1}'
            size = 5
            color = None

        x_path, y_path, z_path = lattice.get_cartesian_coords(path.frac_sites()).T

        fig.add_trace(
            go.Scatter3d(
                x=x_path,
                y=y_path,
                z=z_path,
                mode='markers+lines',
                line={'width': 3},
                marker={
                    'size': size,
                    'color': color,
                    'symbol': 'circle',
                    'opacity': 0.9,
                },
                name=name,
            )
        )


def plot_jumps(jumps: Jumps, *, fig: go.Figure):
    """Ploth jumps in 3D.

    Arguments
    ---------
    paths : Jumps
        Jumps object containing the jumps to plot
    fig : plotly.graph_objects.Figure
        Plotly figure to add traces too
    """
    site_coords = jumps.sites.frac_coords
    lattice = jumps.trajectory.get_lattice()

    for i, j in zip(*np.triu_indices(len(site_coords), k=1)):
        count = jumps.matrix()[i, j] + jumps.matrix()[j, i]
        if count == 0:
            continue

        site_coord_i = tuple(site_coords[i].tolist())
        site_coord_j = tuple(site_coords[j].tolist())

        lw = 1 + np.log(count)

        length, image = lattice.get_distance_and_image(site_coord_i, site_coord_j)

        if np.any(image != 0):
            lines = [(site_coord_i, site_coord_j + image), (site_coord_i - image, site_coord_j)]
        else:
            lines = [(site_coord_i, site_coord_j)]

        for line in lines:
            x, y, z = lattice.get_cartesian_coords(line).T

            fig.add_trace(
                go.Scatter3d(
                    x=x,
                    y=y,
                    z=z,
                    mode='lines',
                    showlegend=False,
                    line_dash='dashdot' if any(image) != 0 else 'solid',
                    line_width=lw * 3,
                    line_color='black',
                )
            )


def update_layout(
    *,
    lattice: Lattice,
    fig: go.Figure,
    title: str = 'Gemdat 3D plot',
    zoom: float = 0.1,
):
    """Update layout, title, scene, etc for figure.

    Arguments
    ---------
    lattice : Lattice
        Lattice information to determine the aspect ratio and camera position
    fig : plotly.graph_objects.Figure
        Plotly figure to update layout of
    zoom : float, optional
        Zoom level
    title : str
        Title of the plot
    """
    fig.update_layout(
        title=title,
        scene={
            'aspectmode': 'manual',
            'aspectratio': {
                'x': lattice.a * zoom,
                'y': lattice.b * zoom,
                'z': lattice.c * zoom,
            },
            'xaxis_title': 'X (Å)',
            'yaxis_title': 'Y (Å)',
            'zaxis_title': 'Z (Å)',
        },
        legend={
            'orientation': 'h',
            'yanchor': 'bottom',
            'xanchor': 'left',
            'x': 0,
            'y': -0.1,
        },
        showlegend=True,
        margin={'l': 0, 'r': 0, 'b': 0, 't': 0},
        scene_camera={
            'projection': {'type': 'orthographic'},
            'eye': {
                'x': -lattice.a * 0.05,
                'y': -lattice.b * 0.2,
                'z': lattice.c * 0.15,
            },
        },
    )


def plot_3d(
    *,
    volume: Volume | None = None,
    structure: Structure | None = None,
    paths: Pathway | list[Pathway] | None = None,
    jumps: Jumps | None = None,
    lattice: Lattice | None = None,
    title: str = '3D plot',
    levels: int = 3,
) -> go.Figure:
    """Plot 3d.

    `levels` sets the number of density isosurfaces.
    """
    fig = go.Figure()

    if not lattice:
        if volume:
            lattice = volume.lattice
        elif structure:
            lattice = structure.lattice
        elif jumps:
            lattice = jumps.trajectory.get_lattice()
        else:
            raise ValueError(
                'Lattice cannot be determined form volume, structure, or jumps object.'
            )
    else:
        raise ValueError('Cannot derive lattice from input.')

    plot_lattice_vectors(lattice, fig=fig)

    if volume:
        plot_volume(volume, lattice=lattice, fig=fig, levels=levels)

    if structure:
        plot_structure(structure=structure, lattice=lattice, fig=fig)

    if paths:
        plot_paths(paths=paths, lattice=lattice, fig=fig)

    if jumps:
        plot_jumps(jumps=jumps, fig=fig)

    update_layout(title=title, lattice=lattice, fig=fig)

    return fig
