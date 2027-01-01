import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from archetypes.processing import sort_by_coefficients

from .utils import archetype_legend, archetype_style


def heatmap(
    data,
    coefficients=None,
    ax=None,
    colors=None,
    labels=None,
    legend=True,
    reorder=False,
    **params,
):
    """
    A heatmap of the *data*.

    If coefficients are provided, rows and columns are grouped by their main archetype, which is
    shown as a colored strip next to them. To show only the closest samples to each archetype, select
    them first with :func:`archetypes.processing.get_closest_n`.

    Parameters
    ----------
    data : array-like of shape (n_rows, n_columns)
        The data to plot.
    coefficients : list of two array-like or None
        The coefficients of the rows and of the columns. If None, the data is not sorted.
    ax : matplotlib.axes.Axes or None
        The axes to plot on. If None, the current axes are used.
    colors : list of two, str, Colormap or None
        The colors of the row archetypes and of the column archetypes, or a colormap for both.
        If None, the matplotlib color cycle is used.
    labels : list of two lists of str or None
        The labels of the row archetypes and of the column archetypes. If None, their indices are
        used.
    legend : bool, default=True
        Whether to show the archetype legends. Only used if coefficients are provided.
    reorder : bool, default=False
        Whether to reorder the archetypal groups by size.
    **params : dict, optional
        The parameters to pass to the heatmap. ``ax.matshow(..., **params)``

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"data must be 2D, got {data.ndim}D")

    if coefficients is not None:
        if len(coefficients) != 2:
            raise ValueError(f"coefficients must be a list of 2 arrays, got {len(coefficients)}")

        # reorder permutes the archetypes, so take their indices from the original coefficients
        groups = [np.argmax(c, axis=1) for c in coefficients]
        data, _, perms = sort_by_coefficients(data, coefficients, reorder=reorder)
        groups = [group[perm] for group, perm in zip(groups, perms)]

    if ax is None:
        ax = plt.gca()

    ax.matshow(data, **{"cmap": "Greys", "aspect": "auto", "interpolation": "none", **params})
    ax.set(xticks=[], yticks=[])

    if coefficients is None:
        return ax

    if colors is None or not isinstance(colors, (list, tuple)):
        colors = [colors, colors]
    if labels is None:
        labels = [None, None]

    legends = []
    for axis, group in enumerate(groups):
        colors_i, labels_i = archetype_style(
            np.shape(coefficients[axis])[1], colors[axis], labels[axis]
        )
        edges = np.r_[0, np.flatnonzero(np.diff(group)) + 1, len(group)]
        for start, end in zip(edges[:-1], edges[1:]):
            # The strips are just outside the axes: rows on the left, columns on the top
            if axis == 0:
                box, transform = ((-0.04, start - 0.5), 0.03, end - start), ax.get_yaxis_transform()
            else:
                box, transform = ((start - 0.5, 1.01), end - start, 0.03), ax.get_xaxis_transform()
            strip = Rectangle(
                *box, color=colors_i[group[start]], lw=0, transform=transform, clip_on=False
            )
            ax.add_artist(strip)
        for edge in edges[1:-1]:
            (ax.axhline if axis == 0 else ax.axvline)(edge - 0.5, color="black", linewidth=1)
        legends.append((colors_i, labels_i))

    if legend:
        rows, columns = legends
        ax.add_artist(archetype_legend(ax, *rows, title="Row archetypes"))
        archetype_legend(ax, *columns, title="Column archetypes", loc="lower left")

    return ax
