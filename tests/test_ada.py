from itertools import combinations

import numpy as np
import pytest
from archetypes.numpy._projection import active_set_rows
from sklearn.datasets import load_wine

from archetypes import ADA
from archetypes.numpy._active_set import solve_simplex
from archetypes.numpy._swap import _best_swap, assign


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_solve_simplex_is_optimal(k):
    rng = np.random.default_rng(k)
    X, D = rng.normal(size=(200, 5)), rng.normal(size=(k, 5)) * 10.0 ** rng.integers(-2, 3, (k, 1))

    A = solve_simplex(X @ D.T, D @ D.T)

    assert A.min() >= 0
    np.testing.assert_allclose(A.sum(axis=1), 1)
    # no archetype is on the side of the residual
    R = X - A @ D
    slope = R @ D.T - np.sum(R * (A @ D), axis=1, keepdims=True)
    assert slope.max() < 1e-6 * np.sum(D**2)


def test_solve_simplex_with_repeated_archetypes():
    X = np.random.default_rng(0).normal(size=(50, 3))
    D = X[[0, 1, 1, 2]]

    A = solve_simplex(X @ D.T, D @ D.T)

    np.testing.assert_allclose(np.sum((X - A @ D) ** 2), assign(X, [0, 1, 2])[1], rtol=1e-6)


def test_solve_simplex_drops_coefficients_that_are_almost_zero():
    A = np.array([[0.0, 0], [1, 0], [0, 1]])
    # some of these coefficients are positive, but small enough to be dropped
    X = np.column_stack([np.full(4001, 0.5), np.linspace(-2e-12, 2e-12, 4001)])
    S = np.full((4001, 3), 1 / 3)

    rounds = active_set_rows(X @ A.T, A @ A.T, S, 1.0)

    np.testing.assert_allclose(S @ A, X, atol=1e-11)
    assert rounds < 10


def test_solve_simplex_does_not_depend_on_the_start():
    rng = np.random.default_rng(0)
    X, A = rng.normal(size=(200, 5)), 2 * rng.normal(size=(6, 5))
    XAt, gram = X @ A.T, A @ A.T
    expected = solve_simplex(XAt, gram)

    for start in (rng.dirichlet(np.ones(6), 200), np.zeros((200, 6))):
        before = start.copy()
        np.testing.assert_allclose(solve_simplex(XAt, gram, start), expected, atol=1e-9)
        np.testing.assert_array_equal(start, before)


@pytest.mark.parametrize("k", [1, 3])
def test_solve_simplex_with_archetypes_almost_at_the_origin(k):
    rng = np.random.default_rng(0)
    X, A = rng.normal(size=(50, 4)), 1e-16 * rng.normal(size=(k, 4))

    S = solve_simplex(X @ A.T, A @ A.T)

    assert S.min() >= 0
    np.testing.assert_allclose(S.sum(axis=1), 1)


@pytest.mark.parametrize("seed", range(5))
def test_best_swap_is_the_best_of_all(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, 3)) * [1, 10, 100]
    indices = rng.choice(40, 3, replace=False)
    swaps = [
        np.append(np.delete(indices, j), i) for j in range(3) for i in range(40) if i not in indices
    ]
    best = min(assign(X, new)[1] for new in swaps)

    found = _best_swap(X, np.sum(X**2, axis=1), indices, assign(X, indices)[1])

    np.testing.assert_allclose(assign(X, found)[1], best)


def test_finds_the_optimum():
    X = np.random.default_rng(1).uniform(size=(20, 3))
    optimum = min(assign(X, list(indices))[1] for indices in combinations(range(20), 3))

    model = ADA(3, n_init=5, random_state=0).fit(X)

    np.testing.assert_allclose(model.rss_, optimum)


def test_loss_never_increases_and_rss_is_right_with_large_values():
    X = load_wine().data  # not scaled on purpose
    model = ADA(3, random_state=0).fit(X)

    assert np.all(np.diff(model.loss_) <= 0)
    np.testing.assert_allclose(model.rss_, np.sum((X - model.S_ @ model.archetypes_) ** 2))
    np.testing.assert_array_equal(model.archetypes_, X[model.C_.argmax(axis=1)])


def test_subsamples():
    rng = np.random.default_rng(0)
    X = rng.dirichlet([0.3] * 3, 400) @ np.eye(3)

    full = ADA(3, random_state=0).fit(X)
    model = ADA(3, subsample_size=50, random_state=0).fit(X)

    assert model.coefficients_.shape == (400, 3)
    np.testing.assert_allclose(model.rss_, np.sum((X - model.S_ @ model.archetypes_) ** 2))
    assert np.all(np.diff(model.loss_) <= 0)
    assert full.rss_ <= model.rss_ * (1 + 1e-6)
    assert model.rss_ < 0.1 * np.sum((X - X.mean(axis=0)) ** 2)


def test_subsample_size_is_checked():
    with pytest.raises(ValueError, match="subsample_size=2"):
        ADA(3, subsample_size=2).fit(np.ones((10, 2)))
