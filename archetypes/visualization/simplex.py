from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np

from .utils import archetype_legend, archetype_style


def simplex(
    coefficients,
    ax=None,
    colors=None,
    labels=None,
    legend=True,
    edges_kw=None,
    vertices_kw=None,
    **params,
):
    """
    A simplex plot of the *coefficients*: each observation is a point placed among the archetypes.

    With more than three archetypes the 2D projection is ambiguous, as different coefficients can
    share the same position. Use :func:`stacked_bar` to read them exactly.

    Parameters
    ----------
    coefficients : array-like of shape (n_samples, n_archetypes)
        The coefficients to plot. They must be non-negative and each row must sum to 1.
    ax : matplotlib.axes.Axes or None
        The axes to plot on. If None, the current axes are used.
    colors : list of colors, str, Colormap or None
        One color per archetype, or a colormap. If None, the matplotlib color cycle is
        used.
    labels : list of str or None
        One label per archetype. If None, their indices are used.
    legend : bool, default=True
        Whether to show the archetype legend.
    edges_kw : dict or None
        The parameters to pass to the edges plot. ``ax.plot(..., **edges_kw)``
        Use ``{"visible": False}`` to hide them.
    vertices_kw : dict or None
        The parameters to pass to the vertices plot, i.e., the archetypes.
        ``ax.scatter(..., **vertices_kw)``. Use ``{"visible": False}`` to hide them.
    **params : dict, optional
        The parameters to pass to the observations plot. ``ax.scatter(..., **params)``
        If `c` contains archetype indices and `cmap` is not given, each observation gets the color
        of its archetype.

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    coefficients = np.asarray(coefficients)
    if np.any(coefficients < 0):
        raise ValueError("coefficients must be non-negative")
    if not np.allclose(coefficients.sum(axis=1), 1):
        raise ValueError("rows must sum to 1")

    if ax is None:
        ax = plt.gca()

    n_archetypes = coefficients.shape[1]
    colors, labels = archetype_style(n_archetypes, colors, labels)

    # The first archetype is at the top
    theta = np.pi / 2 + np.linspace(0, 2 * np.pi, n_archetypes, endpoint=False)
    vertices = np.column_stack((np.cos(theta), np.sin(theta)))

    edges_kw = {"color": "black", "linewidth": 1, "zorder": 0, **(edges_kw or {})}
    for edge in combinations(vertices, 2):
        ax.plot(*np.transpose(edge), **edges_kw)

    vertices_kw = {"s": 100, "zorder": 2, **(vertices_kw or {})}
    if "c" not in vertices_kw:
        vertices_kw.setdefault("color", colors)
    ax.scatter(*vertices.T, **vertices_kw)

    if "c" not in params:
        params.setdefault("color", "lightgray")
    elif "cmap" not in params:
        c = np.asarray(params["c"])
        if c.ndim == 1 and np.issubdtype(c.dtype, np.integer):
            if np.all((c >= 0) & (c < n_archetypes)):
                params["c"] = colors[c]
    ax.scatter(*(coefficients @ vertices).T, **params)

    ax.axis("off")
    ax.set(aspect="equal", xlim=(-1.15, 1.15), ylim=(-1.15, 1.15))

    if legend:
        archetype_legend(ax, colors, labels)

    return ax
