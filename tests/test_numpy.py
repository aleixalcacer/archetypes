import numpy as np
import pytest
from archetypes.numpy._projection import l1_normalize_proj, unit_simplex_proj
from scipy.sparse import csr_matrix

from archetypes import AA, ADA, NAA, BiAA

# create a test using pytest


@pytest.mark.parametrize(
    "method,method_params",
    [
        ("nnls", None),
        ("nnls", {"max_iter": 100, "sum_to_one_weight": 10}),
        ("pgd", None),
        ("pgd", {"max_step_reductions": 20, "step_shrinkage": 0.8}),
        ("normalized_pgd", None),
        ("normalized_pgd", {"max_step_reductions": 20, "step_shrinkage": 0.8}),
        ("active_set", None),
    ],
)
@pytest.mark.parametrize("data_format", ["dense", "sparse"])
def test_AA(method, method_params, data_format):
    shape = (100, 2)
    data = np.random.uniform(size=(shape))

    if data_format == "sparse":
        if method in ("nnls", "active_set"):
            pytest.skip(f"{method} does not support sparse input")
        data = csr_matrix(data)

    n_archetypes = 4
    model = AA(n_archetypes=n_archetypes, method=method, method_params=method_params)
    trans_data = model.fit_transform(data)

    model = AA(n_archetypes=n_archetypes, method=method, method_params=method_params)
    model = model.fit(data)
    trans_data = model.transform(data)

    assert trans_data.shape == (shape[0], n_archetypes)
    assert np.allclose(model.coefficients_.sum(axis=1), 1.0)
    assert np.allclose(trans_data.sum(axis=1), 1.0)


def test_AA_gives_the_same_with_and_without_the_gram_matrix():
    # X @ X.T is only formed for dense data with at least as many features as samples
    X = np.random.default_rng(0).uniform(size=(20, 50))
    dense, sparse = (AA(3, method="pgd", random_state=0).fit(data) for data in (X, csr_matrix(X)))

    np.testing.assert_allclose(sparse.coefficients_, dense.coefficients_)


@pytest.mark.parametrize("method", ["pgd", "normalized_pgd"])
@pytest.mark.parametrize("data_format", ["dense", "sparse"])
def test_BiAA_is_deprecated_NAA(method, data_format):
    data = np.random.default_rng(0).uniform(size=(30, 20))
    X = csr_matrix(data) if data_format == "sparse" else data
    params = {"n_archetypes": (5, 4), "method": method, "random_state": 0}

    with pytest.warns(FutureWarning, match="Use `NAA` instead"):
        model = BiAA(**params)
    expected = NAA(**params).fit(data)
    model.fit(X)

    np.testing.assert_allclose(model.archetypes_, expected.archetypes_)
    for A, A_expected in zip(model.coefficients_, expected.coefficients_):
        np.testing.assert_allclose(A, A_expected)


@pytest.mark.parametrize(
    "method,method_params",
    [
        ("pgd", None),
        ("pgd", {"max_step_reductions": 20, "step_shrinkage": 0.8}),
        ("normalized_pgd", None),
        ("normalized_pgd", {"max_step_reductions": 20, "step_shrinkage": 0.8}),
    ],
)
@pytest.mark.parametrize(
    "shape,n_archetypes",
    [
        ((200, 300), (3, 4)),
        ((10, 8, 6), (2, 3, 2)),
    ],
)
def test_NAA(method, method_params, shape, n_archetypes):
    data = np.random.uniform(size=(shape))

    model = NAA(n_archetypes=n_archetypes, method=method, method_params=method_params)
    trans_data = model.fit_transform(data)

    model = NAA(n_archetypes=n_archetypes, method=method, method_params=method_params)
    model = model.fit(data)

    for i in range(len(n_archetypes)):
        assert trans_data[i].shape == (shape[i], n_archetypes[i])
        assert np.allclose(model.coefficients_[i].sum(axis=1), 1.0)
        assert np.allclose(trans_data[i].sum(axis=1), 1.0)


@pytest.mark.parametrize("proj_func", [unit_simplex_proj, l1_normalize_proj])
def test_projection(proj_func):
    x = np.random.uniform(size=(100, 4))
    proj_func(x)
    assert np.all(x >= 0)
    assert np.all(x <= 1)
    assert np.allclose(x.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "method,method_params",
    [
        ("nnls", None),
        ("nnls", {"max_iter": 100, "sum_to_one_weight": 10}),
        ("active_set", None),
    ],
)
def test_ADA(method, method_params):
    shape = (100, 2)
    data = np.random.uniform(size=(shape))

    n_archetypes = 4
    model = ADA(n_archetypes=n_archetypes, method=method, method_params=method_params)
    trans_data = model.fit_transform(data)

    model = ADA(n_archetypes=n_archetypes, method=method, method_params=method_params)
    model = model.fit(data)
    trans_data = model.transform(data)

    assert trans_data.shape == (shape[0], n_archetypes)
    assert np.allclose(model.coefficients_.sum(axis=1), 1.0)
    assert np.allclose(trans_data.sum(axis=1), 1.0)


def test_normalization_keeps_the_zeros():
    x = np.array([[2.0, 2, 0, -1], [-1, -2, -3, -4]])
    l1_normalize_proj(x)
    np.testing.assert_array_equal(x, [[0.5, 0.5, 0, 0], [0.25, 0.25, 0.25, 0.25]])


@pytest.mark.parametrize("method", ["nnls", "normalized_pgd", "pgd", "active_set"])
def test_archetypes_are_mixtures_of_a_few_samples(method):
    X = np.random.default_rng(0).uniform(size=(200, 2))
    model = AA(3, method=method, random_state=0).fit(X)
    assert np.count_nonzero(model.arch_coefficients_) < 30


@pytest.mark.parametrize("scale", [1e-4, 1e4])
def test_nnls_does_not_depend_on_units(scale):
    X = np.random.default_rng(0).uniform(size=(50, 3))
    model, scaled = (AA(3, method="nnls", random_state=0).fit(data) for data in (X, scale * X))
    np.testing.assert_allclose(scaled.coefficients_, model.coefficients_, atol=1e-6)
