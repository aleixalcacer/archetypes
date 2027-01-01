import matplotlib.pyplot as plt
import numpy as np

from archetypes.processing import sort_by_coefficients

from .utils import archetype_legend, archetype_style


def stacked_bar(coefficients, ax=None, colors=None, labels=None, legend=True, sort=True, **params):
    """
    A stacked bar plot of the *coefficients*: each bar is an observation, split by archetype.

    Parameters
    ----------
    coefficients : array-like of shape (n_samples, n_archetypes)
        The coefficients to plot.
    ax : matplotlib.axes.Axes or None
        The axes to plot on. If None, the current axes are used.
    colors : list of colors, str, Colormap or None
        One color per archetype, or a colormap. If None, the matplotlib color cycle is
        used.
    labels : list of str or None
        One label per archetype. If None, their indices are used.
    legend : bool, default=True
        Whether to show the archetype legend.
    sort : bool, default=True
        Whether to group the observations by their main archetype. If False, their order is kept.
    **params : dict, optional
        The parameters to pass to the bar plot. ``ax.bar(..., **params)``

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    if ax is None:
        ax = plt.gca()

    coefficients = np.asarray(coefficients)
    if sort:
        coefficients, _, _ = sort_by_coefficients(coefficients, [coefficients])
    n_samples, n_archetypes = coefficients.shape
    colors, labels = archetype_style(n_archetypes, colors, labels)

    params = {"width": 1, **params}
    bottom = np.zeros(n_samples)
    for heights, color in zip(coefficients.T, colors):
        ax.bar(np.arange(n_samples), heights, bottom=bottom, color=color, **params)
        bottom += heights

    ax.spines[:].set_visible(False)
    ax.set(xlabel="Samples", ylabel="Mixture Coefficients", xticks=[], yticks=[])
    ax.margins(0)

    if legend:
        archetype_legend(ax, colors, labels)

    return ax
