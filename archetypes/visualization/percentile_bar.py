import matplotlib.pyplot as plt
import numpy as np

from .utils import archetype_legend, archetype_style


def percentile_bar(
    archetypes,
    data,
    ax=None,
    colors=None,
    labels=None,
    legend=True,
    feature_names=None,
    **params,
):
    """
    A bar plot of the *archetypes*, one row each, as percentiles of each feature in the *data*.

    Parameters
    ----------
    archetypes : array-like of shape (n_archetypes, n_features)
        The archetypes to plot.
    data : array-like of shape (n_samples, n_features)
        The data used to compute the percentiles.
    ax : matplotlib.axes.Axes or None
        The axes to plot on. If None, the current axes are used.
    colors : list of colors, str, Colormap or None
        One color per archetype, or a colormap. If None, the matplotlib color cycle is
        used.
    labels : list of str or None
        One label per archetype. If None, their indices are used.
    legend : bool, default=True
        Whether to show the archetype legend.
    feature_names : list of str or None
        One name per feature. If None, their indices are used.
    **params : dict, optional
        The parameters to pass to the bar plot. ``ax.bar(..., **params)``

    Returns
    -------
    matplotlib.axes.Axes
        The axes with the plot.
    """
    archetypes, data = np.asarray(archetypes), np.asarray(data)
    n_archetypes, n_features = archetypes.shape
    if data.ndim != 2 or data.shape[1] != n_features:
        raise ValueError(f"data must have shape (n_samples, {n_features}), got {data.shape}")

    if ax is None:
        ax = plt.gca()

    colors, labels = archetype_style(n_archetypes, colors, labels)

    # Each row is 100 units high, plus a gap. The first archetype is at the top.
    bottoms = 125 * np.arange(n_archetypes)[::-1]
    for archetype, bottom, color in zip(archetypes, bottoms, colors):
        percentiles = 100 * np.mean(data <= archetype, axis=0)
        ax.bar(np.arange(n_features), percentiles, bottom=bottom, color=color, **params)
        ax.axhline(bottom, color="black", linewidth=1)
        ax.axhline(bottom + 50, color="gray", linewidth=0.5, linestyle="--")

    ax.spines[:].set_visible(False)
    ax.set_ylabel("Percentile")
    ax.set_yticks(np.add.outer(bottoms, [0, 50, 100]).ravel(), [0, 50, 100] * n_archetypes)
    ax.set_ylim(0, bottoms[0] + 100)
    if feature_names is not None:
        ax.set_xticks(np.arange(n_features), feature_names, rotation=45, ha="right")

    if legend:
        archetype_legend(ax, colors, labels)

    return ax
