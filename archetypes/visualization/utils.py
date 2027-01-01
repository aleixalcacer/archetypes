import warnings

import matplotlib as mpl
import numpy as np
from matplotlib.colors import Colormap, to_rgba_array
from matplotlib.lines import Line2D


def archetype_style(n, colors=None, labels=None):
    """Return the RGBA color and the label of each of the *n* archetypes."""
    if colors is None:
        cycle = mpl.rcParams["axes.prop_cycle"].by_key().get("color", ["black"])
        if n > len(cycle):
            warnings.warn(
                f"{n} archetypes share {len(cycle)} colors, pass colors (e.g. 'viridis') to "
                "tell them apart",
                stacklevel=3,
            )
        colors = [cycle[i % len(cycle)] for i in range(n)]
    elif isinstance(colors, (str, Colormap)):
        colors = mpl.colormaps.get_cmap(colors)(np.linspace(0, 1, n))
    colors = to_rgba_array(colors)
    labels = [str(i) for i in range(n)] if labels is None else list(labels)

    if len(colors) != n:
        raise ValueError(f"colors must have one color per archetype ({n}), got {len(colors)}")
    if len(labels) != n:
        raise ValueError(f"labels must have one label per archetype ({n}), got {len(labels)}")
    return colors, labels


def archetype_legend(ax, colors, labels, title="Archetypes", loc="upper left"):
    """Draw the archetype legend, outside the axes on the right."""
    handles = [
        Line2D([], [], linestyle="", marker="o", markersize=8, color=color, label=label)
        for color, label in zip(colors, labels)
    ]
    return ax.legend(
        handles=handles,
        title=title,
        loc=loc,
        bbox_to_anchor=(1.02, 1 if loc == "upper left" else 0),
        borderaxespad=0,
        frameon=False,
        alignment="left",
    )
