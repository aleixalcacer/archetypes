import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_rgba_array

from archetypes.processing import get_closest_n
from archetypes.visualization import heatmap, percentile_bar, simplex, stacked_bar

COEFFICIENTS = np.array([[0.8, 0.2, 0.0], [0.1, 0.9, 0.0], [0.2, 0.2, 0.6], [0.1, 0.2, 0.7]])
DATA = np.arange(16).reshape(4, 4)
COLORS = ["red", "green", "blue"]
LABELS = ["a", "b", "c"]

PLOTS = {
    "simplex": lambda **kw: simplex(COEFFICIENTS, **kw),
    "stacked_bar": lambda **kw: stacked_bar(COEFFICIENTS, **kw),
    "percentile_bar": lambda **kw: percentile_bar(DATA[:3], DATA, **kw),
}


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def legend_info(legend):
    colors = [handle.get_color() for handle in legend.legend_handles]
    return to_rgba_array(colors), [text.get_text() for text in legend.get_texts()]


@pytest.mark.parametrize("plot", PLOTS.values(), ids=PLOTS)
def test_common_parameters(plot):
    _, ax = plt.subplots()
    assert plot(ax=ax, colors=COLORS, labels=LABELS) is ax
    colors, labels = legend_info(ax.get_legend())
    np.testing.assert_array_equal(colors, to_rgba_array(COLORS))
    assert labels == LABELS
    assert ax.get_legend().get_title().get_text() == "Archetypes"

    _, ax = plt.subplots()
    assert plot(ax=ax, legend=False).get_legend() is None

    with pytest.raises(ValueError, match="colors"):
        plot(colors=COLORS[:2])
    with pytest.raises(ValueError, match="labels"):
        plot(labels=LABELS[:2])


def test_same_default_colors():
    legends = [legend_info(plot(ax=plt.figure().gca()).get_legend()) for plot in PLOTS.values()]
    for colors, labels in legends:
        np.testing.assert_array_equal(colors, legends[0][0])
        assert labels == ["0", "1", "2"]


def test_simplex_points_keep_archetype_color_in_subsets():
    ax = simplex(COEFFICIENTS[:2], c=[0, 1], colors=COLORS)
    points = ax.collections[1]
    np.testing.assert_array_equal(points.get_facecolor(), to_rgba_array(COLORS[:2]))


def test_simplex_does_not_modify_user_params():
    vertices_kw = {"s": 10}
    simplex(COEFFICIENTS, vertices_kw=vertices_kw)
    assert vertices_kw == {"s": 10}


def test_simplex_vertices_accept_c():
    ax = simplex(COEFFICIENTS, vertices_kw={"c": COLORS})
    np.testing.assert_array_equal(ax.collections[0].get_facecolor(), to_rgba_array(COLORS))


def test_stacked_bar_colors_each_archetype():
    ax = stacked_bar(COEFFICIENTS, colors=COLORS)
    faces = [patch.get_facecolor() for patch in ax.patches[:: len(COEFFICIENTS)]]
    np.testing.assert_array_equal(faces, to_rgba_array(COLORS))


def test_stacked_bar_sort():
    coefficients = COEFFICIENTS[::-1]
    first = [stacked_bar(coefficients, sort=s, ax=plt.figure().gca()) for s in (True, False)]
    assert [ax.patches[0].get_height() for ax in first] == [0.8, 0.1]


def test_default_colors_follow_the_matplotlib_cycle():
    with plt.rc_context({"axes.prop_cycle": plt.cycler(color=COLORS)}):
        colors, _ = legend_info(simplex(COEFFICIENTS).get_legend())
        np.testing.assert_array_equal(colors, to_rgba_array(COLORS))
        with pytest.warns(UserWarning, match="4 archetypes share 3 colors"):
            simplex(np.eye(4))


def test_percentile_bar_heights():
    ax = percentile_bar([[0, 7], [20, 4]], [[1, 4], [2, 5], [3, 6], [4, 7]])
    assert [patch.get_height() for patch in ax.patches] == [0, 100, 100, 25]
    with pytest.raises(ValueError, match="data"):
        percentile_bar([[0, 7]], [[1], [2]])


@pytest.mark.parametrize("params", [{}, {"reorder": True}])
@pytest.mark.parametrize("n", [None, 1])
def test_heatmap_strips_match_data(n, params):
    main = COEFFICIENTS.argmax(axis=1)
    # Each cell encodes the archetypes of its row and its column
    data = 10 * main[:, None] + main[None, :]
    coefficients = [COEFFICIENTS] * 2
    if n is not None:
        data, coefficients, _ = get_closest_n(data, coefficients, n=n)
    ax = heatmap(data, coefficients, colors=[COLORS, COLORS], labels=[LABELS] * 2, **params)

    shown = ax.images[0].get_array()
    strips = [p for p in ax.patches if not p.get_clip_on()]
    assert len(strips) == 6
    for strip in strips[:3]:
        row = int(strip.get_y() + 0.5)
        assert strip.get_facecolor() == tuple(to_rgba_array(COLORS)[shown[row, 0] // 10])
    for strip in strips[3:]:
        column = int(strip.get_x() + 0.5)
        assert strip.get_facecolor() == tuple(to_rgba_array(COLORS)[shown[0, column] % 10])


def test_heatmap_validation():
    with pytest.raises(ValueError, match="2D"):
        heatmap(DATA[0])
    with pytest.raises(ValueError, match="2 arrays"):
        heatmap(DATA, [COEFFICIENTS])
