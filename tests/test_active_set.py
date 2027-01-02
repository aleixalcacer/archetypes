import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.preprocessing import StandardScaler

from archetypes import AA
from archetypes.numpy._active_set import closest_mixture, fit_active_set
from archetypes.numpy._nnls import fit_nnls

IRIS = load_iris().data
CANCER = StandardScaler().fit_transform(load_breast_cancer().data)


def fit_from(X, indices, fit=fit_active_set, **params):
    """Fit from the given samples as archetypes."""
    X = X - X.mean(axis=0)
    k = len(indices)
    S, C = np.eye(k)[np.zeros(len(X), dtype=int)], np.eye(len(X))[indices]
    return X, *fit(X, S, C, **params)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("data", ["random", "scales", "repeated", "line", "more features"])
def test_closest_mixture_is_optimal(data, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(60, 80 if data == "more features" else 4))
    if data == "scales":
        X *= [1e-2, 1, 1, 1e2]
    elif data == "repeated":
        X = np.repeat(X[:20], 3, axis=0)
    elif data == "line":
        X = X[:, :1] * np.ones(4)
    X -= X.mean(axis=0)
    scale = np.mean(np.sum(X**2, axis=1))

    for target in [
        *rng.normal(size=(10, X.shape[1])) * X.std(axis=0) * 2,
        X[0],
        X[:5].mean(axis=0),
    ]:
        for start in (np.eye(60)[seed], np.full(60, 1 / 60)):
            c = closest_mixture(X, target, start, scale)

            assert c.min() >= 0
            np.testing.assert_allclose(c.sum(), 1)
            # an upper bound of how far the loss is from the minimum
            gradient = 2 * X @ (c @ X - target)
            assert c @ gradient - gradient.min() < 1e-8 * scale


# the losses of SPAMS 2.7.0, the implementation of the authors, after 200 iterations from the same
# archetypes: spams.archetypalAnalysis(X.T, Z0=X[indices].T, stepsFISTA=0, stepsAS=200)
@pytest.mark.parametrize(
    "data,indices,expected",
    [
        (IRIS, [0, 50, 100], 24.872562),
        (IRIS, [10, 60, 110, 140], 15.103685),
        (CANCER, [0, 100, 200, 300], 5827.542),
        (CANCER, [5, 50, 150, 250, 350], 4857.5544),
    ],
)
def test_same_loss_as_the_implementation_of_the_authors(data, indices, expected):
    *_, losses, _ = fit_from(data, indices, max_iter=200, tol=0)

    np.testing.assert_allclose(losses[-1], expected, rtol=1e-5)
    assert np.all(np.diff(losses[1:]) <= 1e-12 * losses[0])


@pytest.mark.parametrize("data,indices", [(IRIS, [10, 60, 110, 140]), (CANCER, [0, 100, 200, 300])])
def test_nnls_gives_the_same_as_active_set(data, indices):
    *_, exact, _ = fit_from(data, indices, max_iter=20, tol=0)
    *_, losses, _ = fit_from(data, indices, fit_nnls, method_params={}, max_iter=20, tol=0)

    np.testing.assert_allclose(losses, exact, rtol=1e-3)


@pytest.mark.parametrize("fit,params", [(fit_active_set, {}), (fit_nnls, {"method_params": {}})])
def test_unused_archetypes_are_replaced(fit, params):
    # a square whose corners are needed, starting from the same corner four times
    corners = np.array([[0.0, 0], [0, 1], [1, 0], [1, 1]])
    X = np.vstack([corners, np.random.default_rng(0).uniform(size=(30, 2))])

    X, S, C, losses, _ = fit_from(X, [0, 0, 0, 0], fit, **params, max_iter=100, tol=1e-6)

    assert S.any(axis=0).all()
    assert losses[-1] < 1e-10
    assert sorted(C.argmax(axis=1)) == [0, 1, 2, 3]


def test_more_archetypes_than_needed():
    X = np.repeat(np.eye(3), 5, axis=0)
    model = AA(5, method="active_set", random_state=0).fit(X)

    assert model.rss_ < 1e-12
    np.testing.assert_allclose(model.arch_coefficients_.sum(axis=1), 1)


def test_one_archetype_is_the_mean():
    model = AA(1, method="active_set").fit(IRIS)
    np.testing.assert_allclose(model.archetypes_, IRIS.mean(axis=0, keepdims=True))


@pytest.mark.parametrize("dtype,tol", [(np.float64, 1e-6), (np.float32, 1e-3)])
def test_does_not_depend_on_units_or_origin(dtype, tol):
    params = {"n_archetypes": 3, "method": "active_set", "random_state": 0}
    model = AA(**params).fit(IRIS.astype(dtype))
    moved = AA(**params).fit((1024 * IRIS + 1000).astype(dtype))

    np.testing.assert_allclose(moved.coefficients_, model.coefficients_, atol=tol)
    np.testing.assert_allclose(model.transform(IRIS.astype(dtype)), model.coefficients_, atol=tol)


def test_wrong_input():
    with pytest.raises(ValueError, match="does not support sparse"):
        AA(3, method="active_set").fit(csr_matrix(IRIS))
    with pytest.raises(TypeError, match="step_size"):
        AA(3, method="active_set", method_params={"step_size": 1}).fit(IRIS)
