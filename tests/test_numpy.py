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
        ("nnls", {"max_iter_optimizer": 100, "const": 10}),
        ("pgd", None),
        ("pgd", {"max_iter_optimizer": 20, "beta": 0.8}),
        ("pseudo_pgd", None),
        ("pseudo_pgd", {"max_iter_optimizer": 20, "beta": 0.8}),
    ],
)
@pytest.mark.parametrize("data_format", ["dense", "sparse"])
def test_AA(method, method_params, data_format):
    shape = (100, 2)
    data = np.random.uniform(size=(shape))

    if data_format == "sparse":
        if method == "nnls":
            pytest.skip("nnls does not support sparse input")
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


# both shapes, because the solver only forms X @ X.T when it is smaller than X
@pytest.mark.parametrize("method", ["pgd", "pseudo_pgd"])
@pytest.mark.parametrize("scale", [2.0**-10, 2.0**10])
@pytest.mark.parametrize("shape", [(60, 5), (20, 50)])
def test_AA_does_not_depend_on_units(method, scale, shape):
    X = np.random.default_rng(0).uniform(size=shape)
    params = {"n_archetypes": 3, "method": method, "random_state": 0}

    model = AA(**params).fit(X)
    scaled = AA(**params).fit(X * scale)

    assert model.n_iter_ > 2
    np.testing.assert_allclose(model.rss_, np.sum((X - model.A_ @ model.archetypes_) ** 2))
    np.testing.assert_allclose(scaled.coefficients_, model.coefficients_)
    np.testing.assert_allclose(scaled.transform(X * scale), model.transform(X))


@pytest.mark.parametrize("method", ["pgd", "pseudo_pgd"])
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
        ("pgd", {"max_iter_optimizer": 20, "beta": 0.8}),
        ("pseudo_pgd", None),
        ("pseudo_pgd", {"max_iter_optimizer": 20, "beta": 0.8}),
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
        ("nnls", {"max_iter_optimizer": 100, "const": 10}),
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
